package com.ie415.vislam.recorder

import android.content.Context
import android.hardware.camera2.CaptureResult
import androidx.annotation.OptIn
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.ImageProxy
import com.ie415.vislam.camera.JpegDiskWriter
import com.ie415.vislam.core.LiveRecordingStats
import com.ie415.vislam.core.ProbedDeviceInfo
import com.ie415.vislam.core.RecordingState
import com.ie415.vislam.sensors.ImuCollector
import com.ie415.vislam.sensors.TimebaseSampler
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.atomic.AtomicInteger

class SessionManager(private val context: Context) {

    private val _recordingState = MutableStateFlow(RecordingState.IDLE)
    val recordingState: StateFlow<RecordingState> = _recordingState.asStateFlow()

    private val _liveStats = MutableStateFlow(LiveRecordingStats())
    val liveStats: StateFlow<LiveRecordingStats> = _liveStats.asStateFlow()

    private var currentSessionDir: File? = null
    private var csvWriter: CsvStreamWriter? = null
    private var jpegWriter: JpegDiskWriter? = null

    val timebaseSampler = TimebaseSampler()
    private val frameIndexCounter = AtomicInteger(0)

    private var sessionStartEpochNs = 0L
    private var lastFrameTimestampNs = 0L
    private var capturedWidth: Int = 1920
    private var capturedHeight: Int = 1440

    lateinit var imuCollector: ImuCollector
        private set

    init {
        imuCollector = ImuCollector(
            context = context,
            timebaseSampler = timebaseSampler,
            onAccelData = { ts, ax, ay, az ->
                if (_recordingState.value == RecordingState.RECORDING) {
                    csvWriter?.logAccel(ts, ax, ay, az)
                }
            },
            onGyroData = { ts, wx, wy, wz ->
                if (_recordingState.value == RecordingState.RECORDING) {
                    csvWriter?.logGyro(ts, wx, wy, wz)
                }
            }
        )
    }

    fun checkFreeStorageBytes(): Long {
        val baseDir = context.getExternalFilesDir("sessions") ?: context.filesDir
        return baseDir.usableSpace
    }

    fun startRecording() {
        if (_recordingState.value != RecordingState.IDLE && _recordingState.value != RecordingState.COMPLETED) return

        // Pre-recording storage check (warn if < 3 GB)
        val freeBytes = checkFreeStorageBytes()
        val minRequiredBytes = 3L * 1024L * 1024L * 1024L // 3 GB
        val isLowStorage = freeBytes < minRequiredBytes
        val freeGb = freeBytes / (1024.0 * 1024.0 * 1024.0)

        val timestampStr = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val sessionName = "dataset_$timestampStr"
        val baseDir = context.getExternalFilesDir("sessions") ?: context.filesDir
        val sessionDir = File(baseDir, sessionName)
        val framesDir = File(sessionDir, "frames")
        framesDir.mkdirs()

        currentSessionDir = sessionDir
        csvWriter = CsvStreamWriter(sessionDir)
        jpegWriter = JpegDiskWriter(framesDir)

        frameIndexCounter.set(0)
        sessionStartEpochNs = System.nanoTime()

        imuCollector.start()
        _recordingState.value = RecordingState.RECORDING
        val initialStatus = if (isLowStorage) {
            "WARN: LOW STORAGE (%.1f GB FREE < 3GB)".format(freeGb)
        } else {
            "RECORDING ACTIVE"
        }
        _liveStats.value = LiveRecordingStats(isRecording = true, statusMessage = initialStatus)
    }

    fun onCameraFrame(imageProxy: ImageProxy, meta: com.ie415.vislam.camera.FrameCaptureMetadata = com.ie415.vislam.camera.FrameCaptureMetadata()) {
        if (_recordingState.value != RecordingState.RECORDING) {
            imageProxy.close()
            return
        }

        val frameIndex = frameIndexCounter.getAndIncrement()
        val timestampNs = imageProxy.imageInfo.timestamp
        lastFrameTimestampNs = timestampNs

        capturedWidth = imageProxy.width
        capturedHeight = imageProxy.height

        val exposureNs = meta.exposureTimeNanos
        val focusDist = meta.focusDistanceDiopters
        val iso = meta.iso

        jpegWriter?.saveFrameAsync(imageProxy, frameIndex) { fileName ->
            csvWriter?.logFrame(frameIndex, timestampNs, fileName, exposureNs, focusDist, iso)
        }

        updateLiveStats()
    }

    private fun updateLiveStats() {
        val frames = frameIndexCounter.get()
        val accel = imuCollector.accelSampleCount.get()
        val gyro = imuCollector.gyroSampleCount.get()
        val elapsedS = (System.nanoTime() - sessionStartEpochNs) / 1_000_000_000.0

        val fps = if (elapsedS > 0) frames / elapsedS else 0.0
        val accelHz = if (elapsedS > 0) accel / elapsedS else 0.0
        val gyroHz = if (elapsedS > 0) gyro / elapsedS else 0.0

        _liveStats.value = LiveRecordingStats(
            framesCaptured = frames,
            accelSamplesCaptured = accel,
            gyroSamplesCaptured = gyro,
            currentFps = fps,
            currentAccelHz = accelHz,
            currentGyroHz = gyroHz,
            elapsedSeconds = elapsedS,
            isRecording = true,
            statusMessage = "RECORDING"
        )
    }

    fun stopRecording(deviceInfo: ProbedDeviceInfo, onExportFinished: (File) -> Unit) {
        if (_recordingState.value != RecordingState.RECORDING) return

        _recordingState.value = RecordingState.PACKAGING
        _liveStats.value = _liveStats.value.copy(statusMessage = "PACKAGING DATASET...")

        imuCollector.stop()
        csvWriter?.flushAndClose()

        val (meanOffset, stdError) = timebaseSampler.computeEmpiricalOffset()
        val updatedDeviceInfo = deviceInfo.copy(
            initialClockOffsetNs = meanOffset,
            clockOffsetStandardErrorNs = stdError
        )

        CoroutineScope(Dispatchers.IO).launch {
            val sessionDir = currentSessionDir ?: return@launch
            val exporter = ZipArchiveExporter(context)
            val zipFile = exporter.exportDataset(
                sessionDir = sessionDir,
                deviceInfo = updatedDeviceInfo,
                totalFrames = frameIndexCounter.get(),
                totalAccel = imuCollector.accelSampleCount.get(),
                totalGyro = imuCollector.gyroSampleCount.get(),
                startTimestampNs = sessionStartEpochNs,
                endTimestampNs = lastFrameTimestampNs,
                width = capturedWidth,
                height = capturedHeight
            )

            _recordingState.value = RecordingState.COMPLETED
            _liveStats.value = _liveStats.value.copy(
                isRecording = false,
                statusMessage = "EXPORT COMPLETE: ${zipFile.name}"
            )
            onExportFinished(zipFile)
        }
    }
}

