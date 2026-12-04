package com.ie415.vislam.core

data class ProbedDeviceInfo(
    val manufacturer: String,
    val model: String,
    val marketName: String,
    val androidVersion: Int,
    val sdkInt: Int,
    val cameraHardwareLevel: String,
    val cameraTimestampSource: String,
    val supportedResolutions: List<String>,
    val focusModes: List<String>,
    val exposureModes: List<String>,
    val accelUncalibratedSupported: Boolean,
    val gyroUncalibratedSupported: Boolean,
    val accelMinDelayUs: Int,
    val gyroMinDelayUs: Int,
    val estimatedMaxAccelHz: Double,
    val estimatedMaxGyroHz: Double,
    val initialClockOffsetNs: Long,
    val clockOffsetStandardErrorNs: Double
)

data class LiveRecordingStats(
    val framesCaptured: Int = 0,
    val accelSamplesCaptured: Int = 0,
    val gyroSamplesCaptured: Int = 0,
    val currentFps: Double = 0.0,
    val currentAccelHz: Double = 0.0,
    val currentGyroHz: Double = 0.0,
    val elapsedSeconds: Double = 0.0,
    val isRecording: Boolean = false,
    val statusMessage: String = "IDLE"
)

enum class RecordingState {
    IDLE,
    RECORDING,
    PACKAGING,
    COMPLETED,
    ERROR
}

