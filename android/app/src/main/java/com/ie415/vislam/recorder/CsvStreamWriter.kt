package com.ie415.vislam.recorder

import java.io.BufferedWriter
import java.io.File
import java.io.FileWriter

class CsvStreamWriter(sessionDir: File) {

    private val imagesWriter: BufferedWriter
    private val accelWriter: BufferedWriter
    private val gyroWriter: BufferedWriter

    init {
        val imagesFile = File(sessionDir, "images.csv")
        val accelFile = File(sessionDir, "imu_accel.csv")
        val gyroFile = File(sessionDir, "imu_gyro.csv")

        imagesWriter = BufferedWriter(FileWriter(imagesFile, false), 32768)
        accelWriter = BufferedWriter(FileWriter(accelFile, false), 32768)
        gyroWriter = BufferedWriter(FileWriter(gyroFile, false), 32768)

        // Write strict headers (extra columns appended for full backward compatibility)
        imagesWriter.write("frame_index,timestamp_nanos,file_name,exposure_time_nanos,focus_distance_diopters,iso\n")
        accelWriter.write("timestamp_nanos,ax,ay,az\n")
        gyroWriter.write("timestamp_nanos,wx,wy,wz\n")
    }

    @Synchronized
    fun logFrame(
        frameIndex: Int,
        timestampNanos: Long,
        fileName: String,
        exposureNanos: Long,
        focusDistanceDiopters: Float = -1f,
        iso: Int = -1
    ) {
        imagesWriter.write("$frameIndex,$timestampNanos,$fileName,$exposureNanos,$focusDistanceDiopters,$iso\n")
    }

    @Synchronized
    fun logAccel(timestampNanos: Long, ax: Float, ay: Float, az: Float) {
        accelWriter.write("$timestampNanos,$ax,$ay,$az\n")
    }

    @Synchronized
    fun logGyro(timestampNanos: Long, wx: Float, wy: Float, wz: Float) {
        gyroWriter.write("$timestampNanos,$wx,$wy,$wz\n")
    }

    fun flushAndClose() {
        try {
            imagesWriter.flush()
            imagesWriter.close()
        } catch (e: Exception) {
            e.printStackTrace()
        }

        try {
            accelWriter.flush()
            accelWriter.close()
        } catch (e: Exception) {
            e.printStackTrace()
        }

        try {
            gyroWriter.flush()
            gyroWriter.close()
        } catch (e: Exception) {
            e.printStackTrace()
        }
    }
}

