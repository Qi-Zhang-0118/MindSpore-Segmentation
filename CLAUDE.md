# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

MindSpore 掌中宝 APP —— 集成 MindSpore Lite 推理框架的 Android 应用，展示图像分类、目标检测、风格迁移等 AI 模型能力。当前已有模型均基于 MindSpore Lite 1.1.0。

## 构建与运行

```bash
# 构建项目（首次构建会自动下载模型和 MindSpore Lite 库）
./gradlew assembleDebug

# 构建并安装到连接的 ARM 手机（仅支持 arm64-v8a 架构）
./gradlew installDebug

# 清理构建产物
./gradlew clean
```

**关键约束**：模型只能在 ARM 架构手机上运行，x86 模拟器无法加载 .ms 模型。

## 项目架构

### 多模块结构

| 模块 | 职责 | 模型加载方式 |
|------|------|-------------|
| `app` | 主应用壳，导航入口 | ARouter 路由跳转 |
| `imageObject` | 图像分类(MobileNetV2) + 目标检测(SSD) | **JNI/C++** → MSNetWork.cpp |
| `styletransfer` | 风格迁移 | **Java API** → LiteSession + Model |
| `custommodel` | 自定义模型加载（当前为 UI 占位，推理为模拟） | Java API（未实际接入） |
| `hms` | HMS ML Kit 功能（分割、OCR、手势等） | HMS SDK，不使用 MindSpore |
| `dance` | 舞蹈骨骼检测 | HMS ML Kit |
| `common` | 公共工具类 | - |
| `customView` | 自定义 UI 组件 | - |
| `mindsporelibrary` | MindSpore Lite AAR 封装 | 静态 AAR 引用 |

### 两种模型集成模式

**模式 A — Java API（推荐新模块使用）**：参考 `styletransfer/StyleTransferModelExecutor.java`
```java
Model model = new Model();
model.loadModel(context, "model.ms");   // assets 内模型
model.loadModel("/path/to/model.ms");   // 文件系统路径
MSConfig msConfig = new MSConfig();
msConfig.init(DeviceType.DT_CPU, NUM_THREADS, CpuBindMode.MID_CPU);
LiteSession session = new LiteSession();
session.init(msConfig);
session.compileGraph(model);
session.runGraph();
// 获取输出
List<MSTensor> inputs = session.getInputs();
Map<String, MSTensor> outputs = session.getOutputMapByTensor();
```

**模式 B — JNI/C++**：参考 `imageObject/` 模块，通过 `System.loadLibrary("mlkit-label-MS")` 调用 C++ 层推理。涉及 CMakeLists.txt 和 cpp/ 目录，更复杂但性能略优。

### 导航路由

所有模块通过 ARouter 跳转，路由路径定义在各模块 Activity 的 `@Route` 注解中：
- `/imageobject/ImageCameraActivity` — 图像分类
- `/imageobject/ObjectPhotoActivity` — 目标检测(照片)
- `/imageobject/ObjectCameraActivity` — 目标检测(相机)
- `/styletransfer/StyleMainActivity` — 风格迁移
- `/custommodel/CustomModelMainActivity` — 自定义模型
- `/hms/PosenetMainActivitys` — 骨骼检测
- `/hms/ImageSegmentationLiveAnalyseActivity` — 图像分割
- `/hms/TextRecognitionActivity` — 文字识别
- `/hms/StillHandGestureAnalyseActivity` — 手势识别
- `/hms/TextTranslationActivity` — 文本翻译

新增功能入口需在 `app/VisionFragment.java` 中添加按钮和路由跳转。

### 模型文件管理

- 模型为 `.ms` 格式（MindSpore Lite），放置在各模块 `src/main/assets/` 目录
- `download.gradle` 在构建时自动从 `https://download.mindspore.cn/model_zoo/official/lite/...` 下载模型
- `aaptOptions { noCompress "ms" }` 防止模型被压缩
- 若手动放置模型到 assets，注释掉 `apply from: 'download.gradle'`

## 技术要点

任务要求：增加一个新模型的调用和展示功能，模型需经过压缩/量化，可部署到手机。

**选定方案：语义分割模型（DeepLabV3）**，详细实施规划见 [PLAN_SEGMENTATION.md](PLAN_SEGMENTATION.md)

### 当前已有模型（不可重复）

| 模型 | 文件 | 用途 | 是否量化 |
|------|------|------|---------|
| MobileNetV2 | mobilenetv2.ms | 图像分类(1000类) | 否 |
| SSD MobileNetV2 | ssd.ms | 目标检测 | 否 |
| Style Predict | style_predict_quant.ms | 风格预测 | 是(quant) |
| Style Transfer | style_transfer_quant.ms | 风格迁移 | 是(quant) |

### 新增模型

| 模型 | 文件 | 用途 | 来源 |
|------|------|------|------|
| DeepLabV3 | deeplabv3.ms | 语义分割(21类VOC) | 官方下载(18.7MB)，后续尝试量化 |

### 新增模块步骤概要

1. 下载 deeplabv3.ms 模型到 `segmentation/src/main/assets/model/`
2. 创建 `segmentation/` 模块（参考 styletransfer 结构）
3. 编写 SegmentationModelExecutor（Java API 加载模型+推理+后处理）
4. 编写 VOCColorTable（21类颜色映射）
5. 编写 Activity + 布局（选图/拍照→推理→展示分割图）
6. 在 VisionFragment 中添加入口按钮和 ARouter 路由
7. 编译、部署到 ARM 手机测试

## 技术要点

- MindSpore Lite 版本：1.1.0（AAR 在 mindsporelibrary 模块）
- 编译 SDK 30，最低 SDK 21，NDK 21.3.6528147
- Java 8，AGP 7.4.2，Gradle 7.5
- 模型推理必须在后台线程执行，UI 更新切回主线程
- 输入图像需预处理为模型要求的尺寸（如 224×224、256×256）
- 风格迁移使用 `Model.loadModel()` 双路径：assets 名或文件绝对路径
