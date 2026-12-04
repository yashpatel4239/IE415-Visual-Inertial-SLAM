package com.ie415.vislam.camera

import android.content.Context
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.util.Size
import androidx.annotation.OptIn
import androidx.camera.camera2.interop.Camera2CameraControl
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.camera2.interop.CaptureRequestOptions
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.AspectRatio
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors

data class FrameCaptureMetadata(
    val exposureTimeNanos: Long = 8333333L,
    val focusDistanceDiopters: Float = -1f,
    val iso: Int = -1
)

class CameraController(
    private val context: Context,
    private val lifecycleOwner: LifecycleOwner,
    private val fixedFocusDistanceDiopters: Float = 0.667f, // ~1.5m target focus distance (1 / 1.5m)
    private val onFrameReceived: (ImageProxy, FrameCaptureMetadata) -> Unit
) {
    private var cameraProvider: ProcessCameraProvider? = null
    private var camera: Camera? = null
    private val analysisExecutor = Executors.newSingleThreadExecutor()
    private val metadataCache = ConcurrentHashMap<Long, FrameCaptureMetadata>()

    @OptIn(ExperimentalCamera2Interop::class)
    fun startCamera(previewSurfaceProvider: Preview.SurfaceProvider, onReady: () -> Unit = {}) {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(context)
        cameraProviderFuture.addListener({
            cameraProvider = cameraProviderFuture.get()

            // Request explicit 4:3 1920x1440 resolution to match calibration
            val targetSize = Size(1920, 1440)
            val resolutionSelector = ResolutionSelector.Builder()
                .setAspectRatioStrategy(
                    AspectRatioStrategy(
                        AspectRatio.RATIO_4_3,
                        AspectRatioStrategy.FALLBACK_RULE_AUTO
                    )
                )
                .setResolutionStrategy(
                    ResolutionStrategy(
                        targetSize,
                        ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER
                    )
                )
                .build()

            val preview = Preview.Builder()
                .setResolutionSelector(resolutionSelector)
                .build()
                .also {
                    it.setSurfaceProvider(previewSurfaceProvider)
                }

            val imageAnalysisBuilder = ImageAnalysis.Builder()
                .setResolutionSelector(resolutionSelector)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)

            // Intercept per-frame CaptureResult (exposure, focus distance, ISO)
            val interopExtender = Camera2Interop.Extender(imageAnalysisBuilder)
            interopExtender.setSessionCaptureCallback(object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(
                    session: CameraCaptureSession,
                    request: CaptureRequest,
                    result: TotalCaptureResult
                ) {
                    val ts = result.get(CaptureResult.SENSOR_TIMESTAMP) ?: return
                    val exposure = result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 8333333L
                    val focusDist = result.get(CaptureResult.LENS_FOCUS_DISTANCE) ?: -1f
                    val iso = result.get(CaptureResult.SENSOR_SENSITIVITY) ?: -1

                    metadataCache[ts] = FrameCaptureMetadata(
                        exposureTimeNanos = exposure,
                        focusDistanceDiopters = focusDist,
                        iso = iso
                    )

                    // Keep cache bounded to latest 100 entries
                    if (metadataCache.size > 100) {
                        val oldest = metadataCache.keys.minOrNull()
                        if (oldest != null) metadataCache.remove(oldest)
                    }
                }
            })

            val imageAnalysis = imageAnalysisBuilder.build().also {
                it.setAnalyzer(analysisExecutor) { imageProxy ->
                    val ts = imageProxy.imageInfo.timestamp
                    val meta = metadataCache.remove(ts) ?: FrameCaptureMetadata()
                    onFrameReceived(imageProxy, meta)
                }
            }

            val cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA

            try {
                cameraProvider?.unbindAll()
                camera = cameraProvider?.bindToLifecycle(
                    lifecycleOwner,
                    cameraSelector,
                    preview,
                    imageAnalysis
                )

                // Lock focus to maintain strict invariant intrinsics
                applyLockedFocus()
                onReady()
            } catch (e: Exception) {
                e.printStackTrace()
            }
        }, ContextCompat.getMainExecutor(context))
    }

    @OptIn(ExperimentalCamera2Interop::class)
    private fun applyLockedFocus() {
        camera?.let { cam ->
            try {
                val camera2Control = Camera2CameraControl.from(cam.cameraControl)
                val cameraManager = context.getSystemService(Context.CAMERA_SERVICE) as? CameraManager

                var supportsManualFocus = false
                if (cameraManager != null) {
                    for (id in cameraManager.cameraIdList) {
                        val chars = cameraManager.getCameraCharacteristics(id)
                        val facing = chars.get(CameraCharacteristics.LENS_FACING)
                        if (facing == CameraCharacteristics.LENS_FACING_BACK) {
                            val minFocusDist = chars.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f
                            val afModes = chars.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES) ?: intArrayOf()
                            val supportsOff = afModes.any { it == CameraMetadata.CONTROL_AF_MODE_OFF }
                            if (minFocusDist > 0f && supportsOff) {
                                supportsManualFocus = true
                            }
                            break
                        }
                    }
                }

                val optionsBuilder = CaptureRequestOptions.Builder()
                if (supportsManualFocus) {
                    // Supported: Lock AF_MODE_OFF with fixed focus distance (~1.5m)
                    optionsBuilder.setCaptureRequestOption(
                        CaptureRequest.CONTROL_AF_MODE,
                        CaptureRequest.CONTROL_AF_MODE_OFF
                    )
                    optionsBuilder.setCaptureRequestOption(
                        CaptureRequest.LENS_FOCUS_DISTANCE,
                        fixedFocusDistanceDiopters
                    )
                } else {
                    // Fallback: Trigger autofocus once at start, then lock
                    optionsBuilder.setCaptureRequestOption(
                        CaptureRequest.CONTROL_AF_MODE,
                        CaptureRequest.CONTROL_AF_MODE_AUTO
                    )
                    optionsBuilder.setCaptureRequestOption(
                        CaptureRequest.CONTROL_AF_TRIGGER,
                        CaptureRequest.CONTROL_AF_TRIGGER_START
                    )
                }

                camera2Control.setCaptureRequestOptions(optionsBuilder.build())
            } catch (e: Exception) {
                e.printStackTrace()
            }
        }
    }

    fun stopCamera() {
        cameraProvider?.unbindAll()
    }
}
