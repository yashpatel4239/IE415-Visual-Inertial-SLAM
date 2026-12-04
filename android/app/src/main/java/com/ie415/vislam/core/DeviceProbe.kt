package com.ie415.vislam.core

import android.content.Context
import android.graphics.ImageFormat
import android.hardware.Sensor
import android.hardware.SensorManager
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.os.Build

object DeviceProbe {

    fun probeDevice(context: Context): ProbedDeviceInfo {
        val cameraManager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager

        var hwLevelStr = "UNKNOWN"
        var timeSourceStr = "UNKNOWN"
        val supportedResolutions = mutableListOf<String>()
        val focusModes = mutableListOf<String>()
        val exposureModes = mutableListOf<String>()

        try {
            val rearCameraId = cameraManager.cameraIdList.firstOrNull { id ->
                val chars = cameraManager.getCameraCharacteristics(id)
                val facing = chars.get(CameraCharacteristics.LENS_FACING)
                facing == CameraCharacteristics.LENS_FACING_BACK
            } ?: cameraManager.cameraIdList.firstOrNull()

            if (rearCameraId != null) {
                val chars = cameraManager.getCameraCharacteristics(rearCameraId)

                // 1. Hardware Level
                val level = chars.get(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL)
                hwLevelStr = when (level) {
                    CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_LEGACY -> "LEGACY"
                    CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_LIMITED -> "LIMITED"
                    CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_FULL -> "FULL"
                    CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_3 -> "LEVEL_3"
                    CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_EXTERNAL -> "EXTERNAL"
                    else -> "UNKNOWN ($level)"
                }

                // 2. Timestamp Source
                val timeSource = chars.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE)
                timeSourceStr = when (timeSource) {
                    CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME -> "REALTIME"
                    CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_UNKNOWN -> "UNKNOWN"
                    else -> "UNSPECIFIED"
                }

                // 3. Supported Output Sizes
                val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                if (map != null) {
                    val sizes = map.getOutputSizes(ImageFormat.JPEG) ?: emptyArray()
                    supportedResolutions.addAll(sizes.take(6).map { "${it.width}x${it.height}" })
                }

                // 4. Focus Modes
                val afModes = chars.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES) ?: intArrayOf()
                focusModes.addAll(afModes.map { mode ->
                    when (mode) {
                        CameraCharacteristics.CONTROL_AF_MODE_OFF -> "OFF (MANUAL)"
                        CameraCharacteristics.CONTROL_AF_MODE_AUTO -> "AUTO"
                        CameraCharacteristics.CONTROL_AF_MODE_MACRO -> "MACRO"
                        CameraCharacteristics.CONTROL_AF_MODE_CONTINUOUS_VIDEO -> "CONTINUOUS_VIDEO"
                        CameraCharacteristics.CONTROL_AF_MODE_CONTINUOUS_PICTURE -> "CONTINUOUS_PICTURE"
                        CameraCharacteristics.CONTROL_AF_MODE_EDOF -> "EDOF"
                        else -> "MODE_$mode"
                    }
                })

                // 5. Exposure Modes
                val aeModes = chars.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_MODES) ?: intArrayOf()
                exposureModes.addAll(aeModes.map { mode ->
                    when (mode) {
                        CameraCharacteristics.CONTROL_AE_MODE_OFF -> "OFF (MANUAL)"
                        CameraCharacteristics.CONTROL_AE_MODE_ON -> "ON"
                        CameraCharacteristics.CONTROL_AE_MODE_ON_AUTO_FLASH -> "ON_AUTO_FLASH"
                        CameraCharacteristics.CONTROL_AE_MODE_ON_ALWAYS_FLASH -> "ON_ALWAYS_FLASH"
                        else -> "MODE_$mode"
                    }
                })
            }
        } catch (e: Exception) {
            hwLevelStr = "ERROR (${e.message})"
        }

        // Sensor Probing
        val accelUncal = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER_UNCALIBRATED)
        val accelDefault = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
        val gyroUncal = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE_UNCALIBRATED)
        val gyroDefault = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)

        val activeAccel = accelUncal ?: accelDefault
        val activeGyro = gyroUncal ?: gyroDefault

        val accelMinDelay = activeAccel?.minDelay ?: 0
        val gyroMinDelay = activeGyro?.minDelay ?: 0

        val maxAccelHz = if (accelMinDelay > 0) 1_000_000.0 / accelMinDelay else 0.0
        val maxGyroHz = if (gyroMinDelay > 0) 1_000_000.0 / gyroMinDelay else 0.0

        return ProbedDeviceInfo(
            manufacturer = Build.MANUFACTURER,
            model = Build.MODEL,
            marketName = "${Build.MANUFACTURER} ${Build.MODEL}",
            androidVersion = Build.VERSION.RELEASE.toIntOrNull() ?: 0,
            sdkInt = Build.VERSION.SDK_INT,
            cameraHardwareLevel = hwLevelStr,
            cameraTimestampSource = timeSourceStr,
            supportedResolutions = supportedResolutions,
            focusModes = focusModes,
            exposureModes = exposureModes,
            accelUncalibratedSupported = accelUncal != null,
            gyroUncalibratedSupported = gyroUncal != null,
            accelMinDelayUs = accelMinDelay,
            gyroMinDelayUs = gyroMinDelay,
            estimatedMaxAccelHz = maxAccelHz,
            estimatedMaxGyroHz = maxGyroHz,
            initialClockOffsetNs = 0L,
            clockOffsetStandardErrorNs = 0.0
        )
    }
}

