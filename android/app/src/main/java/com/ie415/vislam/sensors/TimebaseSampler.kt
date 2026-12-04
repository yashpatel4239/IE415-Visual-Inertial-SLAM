package com.ie415.vislam.sensors

import android.os.SystemClock
import kotlin.math.sqrt

class TimebaseSampler {

    private val samples = mutableListOf<Pair<Long, Long>>() // (sensor_timestamp_ns, system_elapsed_ns)
    private val maxSamples = 100

    @Synchronized
    fun addSample(sensorTimestampNs: Long) {
        if (samples.size < maxSamples) {
            val sysNanos = SystemClock.elapsedRealtimeNanos()
            samples.add(Pair(sensorTimestampNs, sysNanos))
        }
    }

    @Synchronized
    fun computeEmpiricalOffset(): Pair<Long, Double> {
        if (samples.isEmpty()) return Pair(0L, 0.0)

        // Compute deltas: delta_i = sys_i - sensor_i
        val deltas = samples.map { (sensor, sys) -> sys - sensor }
        val meanOffset = deltas.average().toLong()

        // Standard error: std / sqrt(N)
        val variance = deltas.map { (it - meanOffset) * (it - meanOffset) }.average()
        val stdDev = sqrt(variance)
        val standardError = stdDev / sqrt(samples.size.toDouble())

        return Pair(meanOffset, standardError)
    }

    @Synchronized
    fun reset() {
        samples.clear()
    }
}

