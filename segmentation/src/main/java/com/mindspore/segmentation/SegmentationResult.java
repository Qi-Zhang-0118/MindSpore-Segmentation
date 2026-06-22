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

import android.graphics.Bitmap;

/**
 * Result of semantic segmentation execution.
 */
public class SegmentationResult {

    /** The colored segmentation mask bitmap */
    private Bitmap maskBitmap;

    /** Names of detected classes */
    private String[] detectedClasses;

    /** Inference time in milliseconds */
    private long inferenceTime;

    public SegmentationResult(Bitmap maskBitmap, String[] detectedClasses, long inferenceTime) {
        this.maskBitmap = maskBitmap;
        this.detectedClasses = detectedClasses;
        this.inferenceTime = inferenceTime;
    }

    public Bitmap getMaskBitmap() {
        return maskBitmap;
    }

    public String[] getDetectedClasses() {
        return detectedClasses;
    }

    public long getInferenceTime() {
        return inferenceTime;
    }

    public void setInferenceTime(long time) {
        this.inferenceTime = time;
    }

    /**
     * Get formatted string of detected classes.
     */
    public String getDetectedClassesString() {
        if (detectedClasses == null || detectedClasses.length == 0) {
            return "None";
        }
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < detectedClasses.length; i++) {
            sb.append(detectedClasses[i]);
            if (i < detectedClasses.length - 1) {
                sb.append(", ");
            }
        }
        return sb.toString();
    }
}
