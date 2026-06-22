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

/**
 * PASCAL VOC 21 classes color table for semantic segmentation visualization.
 * Each class has a unique RGB color for display.
 */
public class VOCColorTable {

    /** Number of classes in PASCAL VOC dataset */
    public static final int NUM_CLASSES = 21;

    /** Class names */
    public static final String[] CLASS_NAMES = {
            "background",    // 0
            "aeroplane",     // 1
            "bicycle",       // 2
            "bird",          // 3
            "boat",          // 4
            "bottle",        // 5
            "bus",           // 6
            "car",           // 7
            "cat",           // 8
            "chair",         // 9
            "cow",           // 10
            "dining table",  // 11
            "dog",           // 12
            "horse",         // 13
            "motorbike",     // 14
            "person",        // 15
            "potted plant",  // 16
            "sheep",         // 17
            "sofa",          // 18
            "train",         // 19
            "tv/monitor"     // 20
    };

    /** RGB colors for each class (index = class id) */
    public static final int[][] COLORS = {
            {0, 0, 0},         // 0: background (black)
            {128, 0, 0},       // 1: aeroplane (maroon)
            {0, 128, 0},       // 2: bicycle (green)
            {128, 128, 0},     // 3: bird (olive)
            {0, 0, 128},       // 4: boat (navy)
            {128, 0, 128},     // 5: bottle (purple)
            {0, 128, 128},     // 6: bus (teal)
            {128, 128, 128},   // 7: car (gray)
            {64, 0, 0},        // 8: cat (dark red)
            {192, 0, 0},       // 9: chair (red)
            {64, 128, 0},      // 10: cow
            {192, 128, 0},     // 11: dining table
            {64, 0, 128},      // 12: dog
            {192, 0, 128},     // 13: horse
            {64, 128, 128},    // 14: motorbike
            {192, 128, 128},   // 15: person (pink)
            {0, 64, 0},        // 16: potted plant
            {128, 64, 0},      // 17: sheep
            {0, 192, 0},       // 18: sofa
            {128, 192, 0},     // 19: train
            {0, 64, 128}       // 20: tv/monitor
    };

    /**
     * Get the color for a given class index.
     * @param classIndex Class index (0-20)
     * @return ARGB color value
     */
    public static int getColor(int classIndex) {
        if (classIndex < 0 || classIndex >= NUM_CLASSES) {
            classIndex = 0; // Default to background for invalid indices
        }
        int[] rgb = COLORS[classIndex];
        // Return ARGB color (alpha = 255, fully opaque)
        return (0xFF << 24) | (rgb[0] << 16) | (rgb[1] << 8) | rgb[2];
    }

    /**
     * Get the class name for a given class index.
     * @param classIndex Class index (0-20)
     * @return Class name string
     */
    public static String getClassName(int classIndex) {
        if (classIndex < 0 || classIndex >= NUM_CLASSES) {
            return "unknown";
        }
        return CLASS_NAMES[classIndex];
    }
}
