package com.ie415.vislam.recorder

import android.content.Context
import android.os.Environment
import com.ie415.vislam.core.ProbedDeviceInfo
import org.json.JSONObject
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

class ZipArchiveExporter(private val context: Context) {

    fun exportDataset(
        sessionDir: File,
        deviceInfo: ProbedDeviceInfo,
        totalFrames: Int,
        totalAccel: Int,
        totalGyro: Int,
        startTimestampNs: Long,
        endTimestampNs: Long,
        width: Int = 1920,
        height: Int = 1440
    ): File {
        // 1. Build and write manifest.json
        val manifestJson = JSONObject().apply {
            put("format_version", "1.0")
            put("session_id", sessionDir.name)
            put("device", JSONObject().apply {
                put("manufacturer", deviceInfo.manufacturer)
                put("model", deviceInfo.model)
                put("market_name", deviceInfo.marketName)
                put("android_version", deviceInfo.androidVersion)
                put("sdk_int", deviceInfo.sdkInt)
                put("camera_hardware_level", deviceInfo.cameraHardwareLevel)
                put("camera_timestamp_source", deviceInfo.cameraTimestampSource)
                put("accel_uncalibrated_supported", deviceInfo.accelUncalibratedSupported)
                put("gyro_uncalibrated_supported", deviceInfo.gyroUncalibratedSupported)
                put("accel_min_delay_us", deviceInfo.accelMinDelayUs)
                put("gyro_min_delay_us", deviceInfo.gyroMinDelayUs)
            })
            put("camera_settings", JSONObject().apply {
                put("target_resolution", JSONObject().apply {
                    put("width", width)
                    put("height", height)
                })
                put("capture_fps", 30)
                put("focus_mode", "LOCKED_FIXED_DISTANCE")
                put("exposure_mode", "AUTO_LOGGED_PER_FRAME")
            })
            put("sensor_settings", JSONObject().apply {
                put("accel_sampling_rate_hz", 200)
                put("gyro_sampling_rate_hz", 200)
                put("clock_source", "CLOCK_BOOTTIME_NANOS")
            })
            put("timebase_verification", JSONObject().apply {
                put("empirical_offset_ns", deviceInfo.initialClockOffsetNs)
                put("standard_error_ns", deviceInfo.clockOffsetStandardErrorNs)
            })
            put("statistics", JSONObject().apply {
                put("total_frames", totalFrames)
                put("total_accel_samples", totalAccel)
                put("total_gyro_samples", totalGyro)
                put("start_timestamp_nanos", startTimestampNs)
                put("end_timestamp_nanos", endTimestampNs)
                val durationS = (endTimestampNs - startTimestampNs) / 1_000_000_000.0
                put("duration_seconds", durationS)
            })
        }

        val manifestFile = File(sessionDir, "manifest.json")
        manifestFile.writeText(manifestJson.toString(2))

        // 2. Target ZIP in Downloads folder (or fallback to external files dir)
        val downloadsDir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
        val targetDir = if (downloadsDir != null && downloadsDir.exists()) downloadsDir else context.getExternalFilesDir(null) ?: sessionDir.parentFile
        val zipFile = File(targetDir, "${sessionDir.name}.zip")

        ZipOutputStream(FileOutputStream(zipFile)).use { zos ->
            compressFile(sessionDir, sessionDir, zos)
        }

        return zipFile
    }

    private fun compressFile(fileToZip: File, baseDir: File, zos: ZipOutputStream) {
        if (fileToZip.isDirectory) {
            val children = fileToZip.listFiles() ?: return
            for (child in children) {
                compressFile(child, baseDir, zos)
            }
        } else {
            val relativePath = baseDir.toURI().relativize(fileToZip.toURI()).path
            val zipEntry = ZipEntry(relativePath)
            zos.putNextEntry(zipEntry)
            FileInputStream(fileToZip).use { fis ->
                fis.copyTo(zos)
            }
            zos.closeEntry()
        }
    }
}

