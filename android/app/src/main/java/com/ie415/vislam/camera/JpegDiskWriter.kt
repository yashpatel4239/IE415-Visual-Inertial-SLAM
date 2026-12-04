package com.ie415.vislam.camera

import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import androidx.camera.core.ImageProxy
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.launch
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.util.concurrent.Executors

class JpegDiskWriter(private val framesDir: File) {

    // Dedicated single-thread executor to maintain sequential disk writing without contention
    private val diskExecutor = Executors.newSingleThreadExecutor().asCoroutineDispatcher()
    private val scope = CoroutineScope(diskExecutor)

    fun saveFrameAsync(imageProxy: ImageProxy, frameIndex: Int, onComplete: (fileName: String) -> Unit) {
        val fileName = "frames/frame_%06d.jpg".format(frameIndex)
        val targetFile = File(framesDir.parentFile, fileName)

        scope.launch {
            try {
                val jpegBytes = imageProxyToJpegByteArray(imageProxy)
                FileOutputStream(targetFile).use { out ->
                    out.write(jpegBytes)
                }
                onComplete(fileName)
            } catch (e: Exception) {
                e.printStackTrace()
            } finally {
                imageProxy.close()
            }
        }
    }

    private fun imageProxyToJpegByteArray(image: ImageProxy): ByteArray {
        if (image.format == ImageFormat.JPEG) {
            val plane = image.planes[0]
            val buffer = plane.buffer
            val bytes = ByteArray(buffer.remaining())
            buffer.get(bytes)
            return bytes
        }

        // Handle YUV_420_888 to JPEG conversion
        val yBuffer = image.planes[0].buffer
        val uBuffer = image.planes[1].buffer
        val vBuffer = image.planes[2].buffer

        val ySize = yBuffer.remaining()
        val uSize = uBuffer.remaining()
        val vSize = vBuffer.remaining()

        val nv21 = ByteArray(ySize + uSize + vSize)

        yBuffer.get(nv21, 0, ySize)
        vBuffer.get(nv21, ySize, vSize)
        uBuffer.get(nv21, ySize + vSize, uSize)

        val yuvImage = YuvImage(nv21, ImageFormat.NV21, image.width, image.height, null)
        val out = ByteArrayOutputStream()
        yuvImage.compressToJpeg(Rect(0, 0, image.width, image.height), 92, out)
        return out.toByteArray()
    }
}

