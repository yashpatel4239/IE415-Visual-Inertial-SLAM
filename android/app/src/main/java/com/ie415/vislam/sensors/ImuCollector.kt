package com.ie415.vislam.sensors

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import java.util.concurrent.atomic.AtomicInteger

class ImuCollector(
    private val context: Context,
    private val timebaseSampler: TimebaseSampler,
    private val onAccelData: (timestampNs: Long, ax: Float, ay: Float, az: Float) -> Unit,
    private val onGyroData: (timestampNs: Long, wx: Float, wy: Float, wz: Float) -> Unit
) : SensorEventListener {

    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager

    private var accelSensor: Sensor? = null
    private var gyroSensor: Sensor? = null

    val accelSampleCount = AtomicInteger(0)
    val gyroSampleCount = AtomicInteger(0)

    private var isCollecting = false

    fun start() {
        if (isCollecting) return

        accelSampleCount.set(0)
        gyroSampleCount.set(0)

        accelSensor = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER_UNCALIBRATED)
            ?: sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)

        gyroSensor = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE_UNCALIBRATED)
            ?: sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)

        accelSensor?.let {
            sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_FASTEST)
        }

        gyroSensor?.let {
            sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_FASTEST)
        }

        isCollecting = true
    }

    fun stop() {
        if (!isCollecting) return
        sensorManager.unregisterListener(this)
        isCollecting = false
    }

    override fun onSensorChanged(event: SensorEvent) {
        if (!isCollecting) return

        val timestampNs = event.timestamp
        timebaseSampler.addSample(timestampNs)

        when (event.sensor.type) {
            Sensor.TYPE_ACCELEROMETER_UNCALIBRATED, Sensor.TYPE_ACCELEROMETER -> {
                accelSampleCount.incrementAndGet()
                onAccelData(timestampNs, event.values[0], event.values[1], event.values[2])
            }
            Sensor.TYPE_GYROSCOPE_UNCALIBRATED, Sensor.TYPE_GYROSCOPE -> {
                gyroSampleCount.incrementAndGet()
                onGyroData(timestampNs, event.values[0], event.values[1], event.values[2])
            }
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {
        // Logged if sensor accuracy degrades
    }
}

