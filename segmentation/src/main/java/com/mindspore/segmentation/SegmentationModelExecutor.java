/**
 * Copyright 2020 Huawei Technologies Co., Ltd
 * <p>
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * <p>
 * http://www.apache.org/licenses/LICENSE-2.0
 * <p>
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package com.mindspore.segmentation;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Color;
import android.os.SystemClock;
import android.util.Log;

import com.mindspore.lite.LiteSession;
import com.mindspore.lite.MSTensor;
import com.mindspore.lite.Model;
import com.mindspore.lite.config.CpuBindMode;
import com.mindspore.lite.config.DeviceType;
import com.mindspore.lite.config.MSConfig;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * DeepLabV3 semantic segmentation model executor.
 * Uses MindSpore Lite Java API for inference.
 * 21-class PASCAL VOC segmentation.
 */
public class SegmentationModelExecutor {

    private static final String TAG = "SegmentationModelExec";

    /** Model input size (DeepLabV3 uses 257x257) */
    private static final int INPUT_SIZE = 257;

    /** Number of segmentation classes */
    private static final int NUM_CLASSES = 21;

    /** Number of threads for inference */
    private static final int NUM_THREADS = 4;

    /** ImageNet normalization parameters */
    private static final float[] MEAN = {0.485f, 0.456f, 0.406f};
    private static final float[] STD = {0.229f, 0.224f, 0.225f};

    private Context mContext;
    private MSConfig msConfig;
    private LiteSession session;
    private Model model;

    private long inferenceTime;

    /**
     * Constructor - initializes the model.
     */
    public SegmentationModelExecutor(Context context) {
        mContext = context;
        init();
    }

    /**
     * Initialize the MindSpore Lite model.
     */
    private void init() {
        // Load the .ms model from assets
        model = new Model();
        boolean loadSuccess = model.loadModel(mContext, "model/deeplabv3.ms");

        if (!loadSuccess) {
            Log.e(TAG, "Failed to load model from assets");
            return;
        }
        Log.d(TAG, "Model loaded successfully");

        // Create and init MSConfig
        msConfig = new MSConfig();
        if (!msConfig.init(DeviceType.DT_CPU, NUM_THREADS, CpuBindMode.MID_CPU)) {
            Log.e(TAG, "MSConfig init failed");
            return;
        }

        // Create LiteSession
        session = new LiteSession();
        if (!session.init(msConfig)) {
            Log.e(TAG, "LiteSession init failed");
            msConfig.free();
            return;
        }

        // Compile graph
        if (!session.compileGraph(model)) {
            Log.e(TAG, "Compile graph failed");
            return;
        }
        Log.d(TAG, "Graph compiled successfully");

        // Free model buffer (can't compile again after this)
        model.freeBuffer();

        // Print tensor info for debugging
        printTensorInfo();
    }

    /**
     * Print input/output tensor information for debugging.
     */
    private void printTensorInfo() {
        try {
            List<MSTensor> inputs = session.getInputs();
            for (int i = 0; i < inputs.size(); i++) {
                MSTensor tensor = inputs.get(i);
                Log.d(TAG, "Input tensor " + i +
                        ", shape: " + Arrays.toString(tensor.getShape()) +
                        ", size: " + tensor.size());
            }

            Map<String, MSTensor> outputs = session.getOutputMapByTensor();
            for (Map.Entry<String, MSTensor> entry : outputs.entrySet()) {
                MSTensor tensor = entry.getValue();
                Log.d(TAG, "Output tensor: " + entry.getKey() +
                        ", shape: " + Arrays.toString(tensor.getShape()) +
                        ", size: " + tensor.size());
            }
        } catch (Exception e) {
            Log.e(TAG, "Error printing tensor info: " + e.getMessage());
        }
    }

    /**
     * Execute segmentation on input bitmap.
     *
     * @param inputBitmap Input image (any size)
     * @return Segmentation result containing colored mask bitmap and detected classes
     */
    public SegmentationResult execute(Bitmap inputBitmap) {
        if (inputBitmap == null) {
            Log.e(TAG, "Input bitmap is null");
            return null;
        }

        if (session == null) {
            Log.e(TAG, "Session is null, model not initialized");
            return null;
        }

        long startTime = SystemClock.uptimeMillis();

        // Preprocess: resize to 257x257 and convert to ByteBuffer
        Bitmap resizedBitmap = Bitmap.createScaledBitmap(inputBitmap, INPUT_SIZE, INPUT_SIZE, true);
        ByteBuffer inputBuffer = preprocessBitmap(resizedBitmap);

        // Set input tensor
        List<MSTensor> inputs = session.getInputs();
        if (inputs.isEmpty()) {
            Log.e(TAG, "No input tensors");
            return null;
        }

        MSTensor inputTensor = inputs.get(0);
        inputTensor.setData(inputBuffer);

        // Run inference
        boolean runSuccess = session.runGraph();
        if (!runSuccess) {
            Log.e(TAG, "Run graph failed");
            return null;
        }

        // Get output
        Map<String, MSTensor> outputs = session.getOutputMapByTensor();
        if (outputs.isEmpty()) {
            Log.e(TAG, "No output tensors");
            return null;
        }

        MSTensor outputTensor = outputs.values().iterator().next();
        float[] outputData = outputTensor.getFloatData();
        int[] outputShape = outputTensor.getShape();

        Log.d(TAG, "Output shape: " + Arrays.toString(outputShape) + ", data length: " + outputData.length);

        // Postprocess: convert output to segmentation mask
        SegmentationResult result = postprocess(outputData, outputShape, inputBitmap.getWidth(), inputBitmap.getHeight());

        inferenceTime = SystemClock.uptimeMillis() - startTime;
        Log.d(TAG, "Inference time: " + inferenceTime + " ms");

        if (result != null) {
            result.setInferenceTime(inferenceTime);
        }

        return result;
    }

    /**
     * Preprocess bitmap to ByteBuffer for model input.
     * Uses ImageNet mean/std normalization (standard for DeepLabV3).
     */
    private ByteBuffer preprocessBitmap(Bitmap bitmap) {
        int width = bitmap.getWidth();
        int height = bitmap.getHeight();

        ByteBuffer buffer = ByteBuffer.allocateDirect(1 * height * width * 3 * 4); // 1 * H * W * 3 * float32
        buffer.order(ByteOrder.nativeOrder());
        buffer.rewind();

        int[] pixels = new int[width * height];
        bitmap.getPixels(pixels, 0, width, 0, 0, width, height);

        for (int i = 0; i < pixels.length; i++) {
            int pixel = pixels[i];
            // Normalize: (pixel/255 - mean) / std
            float r = (((pixel >> 16) & 0xFF) / 255.0f - MEAN[0]) / STD[0];
            float g = (((pixel >> 8) & 0xFF) / 255.0f - MEAN[1]) / STD[1];
            float b = ((pixel & 0xFF) / 255.0f - MEAN[2]) / STD[2];

            buffer.putFloat(r);
            buffer.putFloat(g);
            buffer.putFloat(b);
        }

        buffer.rewind();
        return buffer;
    }

    /**
     * Postprocess model output to create segmentation mask.
     *
     * @param outputData   Raw output from model
     * @param outputShape  Shape of output tensor
     * @param originalWidth  Original image width
     * @param originalHeight Original image height
     * @return SegmentationResult with colored mask and detected classes
     */
    private SegmentationResult postprocess(float[] outputData, int[] outputShape, int originalWidth, int originalHeight) {
        int height, width;

        // Determine output format: [1, H, W, 21] or [1, 21, H, W]
        boolean isNHWC = (outputShape.length == 4 && outputShape[3] == NUM_CLASSES);

        if (isNHWC) {
            // NHWC format: [1, H, W, C]
            height = outputShape[1];
            width = outputShape[2];
        } else if (outputShape.length == 4 && outputShape[1] == NUM_CLASSES) {
            // NCHW format: [1, C, H, W]
            height = outputShape[2];
            width = outputShape[3];
        } else {
            // Fallback: assume 257x257 output
            Log.w(TAG, "Unexpected output shape, assuming 257x257");
            height = INPUT_SIZE;
            width = INPUT_SIZE;
        }

        Log.d(TAG, "Processing output: height=" + height + ", width=" + width + ", isNHWC=" + isNHWC);

        // Create segmentation mask
        int[] maskPixels = new int[height * width];
        Set<Integer> detectedClasses = new HashSet<>();

        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int classIndex = argmax(outputData, outputShape, y, x, isNHWC);
                maskPixels[y * width + x] = VOCColorTable.getColor(classIndex);
                if (classIndex > 0) { // Ignore background
                    detectedClasses.add(classIndex);
                }
            }
        }

        // Create bitmap from mask pixels
        Bitmap maskBitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888);
        maskBitmap.setPixels(maskPixels, 0, width, 0, 0, width, height);

        // Resize mask to original image size
        Bitmap resizedMask = Bitmap.createScaledBitmap(maskBitmap, originalWidth, originalHeight, true);

        // Build class names list
        String[] classNames = new String[detectedClasses.size()];
        int i = 0;
        for (int classIdx : detectedClasses) {
            classNames[i++] = VOCColorTable.getClassName(classIdx);
        }

        return new SegmentationResult(resizedMask, classNames, inferenceTime);
    }

    /**
     * Find the class with maximum probability for a given pixel.
     */
    private int argmax(float[] data, int[] shape, int y, int x, boolean isNHWC) {
        int maxIndex = 0;
        float maxValue = Float.NEGATIVE_INFINITY;

        for (int c = 0; c < NUM_CLASSES; c++) {
            float value;
            if (isNHWC) {
                // NHWC: index = [0, y, x, c]
                int index = y * shape[2] * NUM_CLASSES + x * NUM_CLASSES + c;
                if (index < data.length) {
                    value = data[index];
                } else {
                    value = 0;
                }
            } else {
                // NCHW: index = [0, c, y, x]
                int index = c * shape[2] * shape[3] + y * shape[3] + x;
                if (index < data.length) {
                    value = data[index];
                } else {
                    value = 0;
                }
            }

            if (value > maxValue) {
                maxValue = value;
                maxIndex = c;
            }
        }

        return maxIndex;
    }

    /**
     * Get last inference time in milliseconds.
     */
    public long getInferenceTime() {
        return inferenceTime;
    }

    /**
     * Create overlay bitmap by blending original image with segmentation mask.
     *
     * @param original Original bitmap
     * @param mask     Segmentation mask
     * @param alpha    Blend factor (0.0 = all original, 1.0 = all mask)
     * @return Blended bitmap
     */
    public static Bitmap createOverlay(Bitmap original, Bitmap mask, float alpha) {
        if (original == null || mask == null) return null;
        if (original.getWidth() != mask.getWidth() || original.getHeight() != mask.getHeight()) {
            mask = Bitmap.createScaledBitmap(mask, original.getWidth(), original.getHeight(), true);
        }

        Bitmap result = Bitmap.createBitmap(original.getWidth(), original.getHeight(), Bitmap.Config.ARGB_8888);

        int[] originalPixels = new int[original.getWidth() * original.getHeight()];
        int[] maskPixels = new int[mask.getWidth() * mask.getHeight()];
        int[] resultPixels = new int[originalPixels.length];

        original.getPixels(originalPixels, 0, original.getWidth(), 0, 0, original.getWidth(), original.getHeight());
        mask.getPixels(maskPixels, 0, mask.getWidth(), 0, 0, mask.getWidth(), mask.getHeight());

        for (int i = 0; i < originalPixels.length; i++) {
            int origPixel = originalPixels[i];
            int maskPixel = maskPixels[i];

            int origR = (origPixel >> 16) & 0xFF;
            int origG = (origPixel >> 8) & 0xFF;
            int origB = origPixel & 0xFF;

            int maskR = (maskPixel >> 16) & 0xFF;
            int maskG = (maskPixel >> 8) & 0xFF;
            int maskB = maskPixel & 0xFF;

            // Blend
            int r = (int) (origR * (1 - alpha) + maskR * alpha);
            int g = (int) (origG * (1 - alpha) + maskG * alpha);
            int b = (int) (origB * (1 - alpha) + maskB * alpha);

            resultPixels[i] = (0xFF << 24) | (r << 16) | (g << 8) | b;
        }

        result.setPixels(resultPixels, 0, original.getWidth(), 0, 0, original.getWidth(), original.getHeight());
        return result;
    }
}