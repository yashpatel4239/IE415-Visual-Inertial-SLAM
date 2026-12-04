package com.ie415.vislam.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.ie415.vislam.core.ProbedDeviceInfo

@Composable
fun DiagnosticScreen(deviceInfo: ProbedDeviceInfo) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(Color(0xFF0F172A))
            .padding(16.dp)
            .verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(16.dp)
    ) {
        Text(
            text = "Hardware Capability Diagnostics",
            color = Color.White,
            fontSize = 20.sp,
            fontWeight = FontWeight.Bold
        )

        Text(
            text = "Probed runtime properties on ${deviceInfo.marketName}",
            color = Color(0xFF94A3B8),
            fontSize = 13.sp
        )

        // Device Info Card
        DiagnosticCard(title = "Device Identification") {
            PropRow("Manufacturer", deviceInfo.manufacturer)
            PropRow("Model", deviceInfo.model)
            PropRow("Android Version", "v${deviceInfo.androidVersion} (API ${deviceInfo.sdkInt})")
        }

        // Camera Probe Card
        DiagnosticCard(title = "Camera Subsystem (Camera2)") {
            PropRow("Hardware Level", deviceInfo.cameraHardwareLevel, Color(0xFF38BDF8))
            PropRow("Timestamp Source", deviceInfo.cameraTimestampSource, Color(0xFF4ADE80))
            PropRow("Top Resolutions", deviceInfo.supportedResolutions.take(3).joinToString(", "))
            PropRow("Focus Modes", deviceInfo.focusModes.take(3).joinToString(", "))
            PropRow("Exposure Modes", deviceInfo.exposureModes.take(3).joinToString(", "))
        }

        // IMU Probe Card
        DiagnosticCard(title = "6-Axis IMU (SensorManager)") {
            PropRow(
                "Uncalibrated Accel",
                if (deviceInfo.accelUncalibratedSupported) "SUPPORTED" else "UNSUPPORTED",
                if (deviceInfo.accelUncalibratedSupported) Color(0xFF4ADE80) else Color(0xFFF87171)
            )
            PropRow(
                "Uncalibrated Gyro",
                if (deviceInfo.gyroUncalibratedSupported) "SUPPORTED" else "UNSUPPORTED",
                if (deviceInfo.gyroUncalibratedSupported) Color(0xFF4ADE80) else Color(0xFFF87171)
            )
            PropRow("Accel Min Delay", "${deviceInfo.accelMinDelayUs} μs (~${deviceInfo.estimatedMaxAccelHz.toInt()} Hz max)")
            PropRow("Gyro Min Delay", "${deviceInfo.gyroMinDelayUs} μs (~${deviceInfo.estimatedMaxGyroHz.toInt()} Hz max)")
        }
    }
}

@Composable
fun DiagnosticCard(title: String, content: @Composable ColumnScope.() -> Unit) {
    Card(
        colors = CardDefaults.cardColors(containerColor = Color(0xFF1E293B)),
        shape = MaterialTheme.shapes.medium,
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Text(
                text = title.uppercase(),
                color = Color(0xFF38BDF8),
                fontSize = 12.sp,
                fontWeight = FontWeight.Bold,
                letterSpacing = 1.sp
            )
            HorizontalDivider(color = Color(0xFF334155))
            content()
        }
    }
}

@Composable
fun PropRow(label: String, value: String, valueColor: Color = Color(0xFFE2E8F0)) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Text(text = label, color = Color(0xFF94A3B8), fontSize = 13.sp)
        Text(
            text = value,
            color = valueColor,
            fontSize = 13.sp,
            fontFamily = FontFamily.Monospace,
            fontWeight = FontWeight.Medium
        )
    }
}

