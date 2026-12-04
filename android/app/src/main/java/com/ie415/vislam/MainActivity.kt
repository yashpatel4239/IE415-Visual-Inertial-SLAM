package com.ie415.vislam

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.view.PreviewView
import androidx.compose.foundation.layout.*
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.Videocam
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.core.content.ContextCompat
import com.ie415.vislam.camera.CameraController
import com.ie415.vislam.core.DeviceProbe
import com.ie415.vislam.core.ProbedDeviceInfo
import com.ie415.vislam.recorder.SessionManager
import com.ie415.vislam.ui.DiagnosticScreen
import com.ie415.vislam.ui.RecordingScreen
import com.ie415.vislam.ui.theme.IE415Theme

class MainActivity : ComponentActivity() {

    private lateinit var sessionManager: SessionManager
    private lateinit var cameraController: CameraController
    private lateinit var probedInfo: ProbedDeviceInfo

    private var previewView: PreviewView? = null

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { permissions ->
        val cameraGranted = permissions[Manifest.permission.CAMERA] ?: false
        if (cameraGranted) {
            initCamera()
        } else {
            Toast.makeText(this, "Camera permission is required for VI-SLAM", Toast.LENGTH_LONG).show()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        probedInfo = DeviceProbe.probeDevice(this)
        sessionManager = SessionManager(this)

        cameraController = CameraController(
            context = this,
            lifecycleOwner = this,
            onFrameReceived = { imageProxy, metadata ->
                sessionManager.onCameraFrame(imageProxy, metadata)
            }
        )

        checkAndRequestPermissions()

        setContent {
            IE415Theme {
                var selectedTab by remember { mutableIntStateOf(0) }
                val recordingState by sessionManager.recordingState.collectAsState()
                val liveStats by sessionManager.liveStats.collectAsState()

                Scaffold(
                    bottomBar = {
                        NavigationBar(containerColor = Color(0xFF0F172A)) {
                            NavigationBarItem(
                                selected = selectedTab == 0,
                                onClick = { selectedTab = 0 },
                                icon = { Icon(Icons.Default.Videocam, contentDescription = "Record") },
                                label = { Text("Recorder") },
                                colors = NavigationBarItemDefaults.colors(
                                    selectedIconColor = Color(0xFF0EA5E9),
                                    selectedTextColor = Color(0xFF0EA5E9),
                                    indicatorColor = Color(0xFF1E293B)
                                )
                            )
                            NavigationBarItem(
                                selected = selectedTab == 1,
                                onClick = { selectedTab = 1 },
                                icon = { Icon(Icons.Default.Info, contentDescription = "Diagnostics") },
                                label = { Text("Diagnostics") },
                                colors = NavigationBarItemDefaults.colors(
                                    selectedIconColor = Color(0xFF0EA5E9),
                                    selectedTextColor = Color(0xFF0EA5E9),
                                    indicatorColor = Color(0xFF1E293B)
                                )
                            )
                        }
                    }
                ) { innerPadding ->
                    Box(modifier = Modifier.padding(innerPadding)) {
                        when (selectedTab) {
                            0 -> RecordingScreen(
                                recordingState = recordingState,
                                liveStats = liveStats,
                                onBindPreview = { pv ->
                                    previewView = pv
                                    if (hasCameraPermission()) {
                                        initCamera()
                                    }
                                },
                                onStartRecording = {
                                    sessionManager.startRecording()
                                },
                                onStopRecording = {
                                    sessionManager.stopRecording(probedInfo) { zipFile ->
                                        runOnUiThread {
                                            Toast.makeText(
                                                this@MainActivity,
                                                "Exported: ${zipFile.name} in Downloads",
                                                Toast.LENGTH_LONG
                                            ).show()
                                        }
                                    }
                                }
                            )
                            1 -> DiagnosticScreen(deviceInfo = probedInfo)
                        }
                    }
                }
            }
        }
    }

    private fun hasCameraPermission(): Boolean {
        return ContextCompat.checkSelfPermission(
            this,
            Manifest.permission.CAMERA
        ) == PackageManager.PERMISSION_GRANTED
    }

    private fun checkAndRequestPermissions() {
        val permissions = mutableListOf(Manifest.permission.CAMERA)
        if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.S) {
            permissions.add(Manifest.permission.HIGH_SAMPLING_RATE_SENSORS)
        }

        val missing = permissions.filter {
            ContextCompat.checkSelfPermission(this, it) != PackageManager.PERMISSION_GRANTED
        }

        if (missing.isNotEmpty()) {
            permissionLauncher.launch(missing.toTypedArray())
        }
    }

    private fun initCamera() {
        previewView?.let { pv ->
            cameraController.startCamera(pv.surfaceProvider)
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraController.stopCamera()
    }
}

