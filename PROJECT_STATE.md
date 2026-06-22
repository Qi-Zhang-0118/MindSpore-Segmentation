# PROJECT_STATE.md

## 项目概述
MindSpore 掌中宝 APP —— Android 应用，集成 MindSpore Lite 推理框架，展示图像分类、目标检测、风格迁移等 AI 模型。

## 技术架构
- Android (SDK 21-30), Java 8, Gradle 7.5, AGP 7.4.2
- MindSpore Lite 1.1.0 (Java API + JNI/C++ 两种集成方式)
- ARouter 跨模块路由, MVP 架构
- 仅支持 arm64-v8a 架构

## 当前进度
- [x] 图像分类 (MobileNetV2) — imageObject 模块，JNI 方式
- [x] 目标检测 (SSD) — imageObject 模块，JNI 方式
- [x] 风格迁移 (Style Predict + Transfer) — styletransfer 模块，Java API
- [x] HMS ML Kit 功能 (分割/OCR/手势/翻译/骨骼) — hms 模块
- [x] 自定义模型 UI 占位 — custommodel 模块（推理为模拟，未实际接入 MindSpore）
- [ ] **课程作业：新增语义分割模块 (DeepLabV3)** — 详细规划见 PLAN_SEGMENTATION.md

## 当前作业进展

### Step 1-6: 代码编写 ✅ 已完成
- [x] Step 1: 模型准备 - 创建 download.gradle，构建时自动下载 deeplabv3.ms
- [x] Step 2: 创建 segmentation 模块骨架 - build.gradle、AndroidManifest.xml 等
- [x] Step 3: 编写 SegmentationModelExecutor 推理引擎
- [x] Step 4: 编写 VOCColorTable 颜色映射（21 类 PASCAL VOC）
- [x] Step 5: 编写 Activity 和 UI 布局
- [x] Step 6: 注册路由与添加入口 - 在高级区添加「Semantic Segmentation」按钮

### Step 7: 编译、部署、测试 🔄 进行中

#### 2026-06-17 编译进度记录

**1. Android Studio 安装**
- [x] 下载 Android Studio (ARM 版本 for Apple Silicon)
- [x] 安装并完成 Standard Setup
- [x] SDK 自动下载到 `~/Library/Android/sdk`

**2. NDK 安装问题**
- [x] 首次编译报错：缺少 NDK 21.3.6528147
- [x] 通过 Android Studio SDK Manager 安装 NDK
- [ ] **当前问题**：NDK 21.3.6528147 不支持 Apple Silicon (ARM Mac)

**3. Apple Silicon 兼容性问题**
- **错误信息**：`Bad CPU type in executable`
- **原因**：NDK 21.3.6528147 (2020年发布) 只有 x86_64 编译器，没有 ARM 版本
- **解决方案**：安装 Rosetta 2，让 Mac 能运行 Intel 程序
- [x] 执行：`softwareupdate --install-rosetta --agree-to-license`
- [x] 安装成功

**4. 编译结果**
- [x] 执行：`./gradlew assembleDebug`
- [x] **BUILD SUCCESSFUL in 27s** ✅
- [x] APK 生成：`app/build/outputs/apk/debug/app-debug.apk` (127MB)

**5. 部署到手机**
- [x] 连接 Redmi Note 12 Turbo（USB 调试模式）
- [x] 首次安装失败：签名冲突 → `adb uninstall com.mindspore.himindspore` 卸载旧版
- [x] 二次安装失败：手机限制安装 → 用户在手机上允许 USB 安装
- [x] **安装成功** ✅

**6. 首次功能测试结果**
- [x] APP 启动正常，语义分割入口可点击
- [x] 相册选图 → 执行分割 → 基本功能可用
- ⚠️ **问题 1：分割效果差** — 简单图像尚可，复杂图像几乎全部分为背景
- ⚠️ **问题 2：相机拍照后图片无法显示** — 拍照返回后 ImageView 为空

**7. 其他已解决的问题**
- [x] MSTensor.name() 方法不存在 → 已修复，移除了该调用
- [x] MindSpore Lite AAR 路径问题 → clean 后自动解决

---

#### 2026-06-22 Bug 修复记录

**Bug 1：分割效果差（复杂图像几乎全部分为背景）**

- **根因分析**：预处理使用了简单的 `[0,1]` 归一化（`pixel / 255.0f`），但 DeepLabV3 模型训练时使用的是 **ImageNet 均值/标准差归一化**
- **修复方案**：将预处理从 `pixel / 255.0f` 改为 `(pixel / 255.0f - mean) / std`
- **修改文件**：`segmentation/src/main/java/com/mindspore/segmentation/SegmentationModelExecutor.java`
- **具体改动**：
  - 新增常量：`MEAN = {0.485f, 0.456f, 0.406f}`，`STD = {0.229f, 0.224f, 0.225f}`
  - `preprocessBitmap()` 方法中，每个通道的归一化从：
    ```java
    float r = (pixel >> 16 & 0xFF) / 255.0f;
    ```
    改为：
    ```java
    float r = ((pixel >> 16 & 0xFF) / 255.0f - MEAN[0]) / STD[0];
    ```
    （G、B 通道同理）
- **预期效果**：分割精度显著提升，复杂图像中的人物、车辆、动物等应能正确识别

**Bug 2：相机拍照后图片无法显示**

- **根因分析**：FileProvider authority 不匹配
  - segmentation 模块的 AndroidManifest.xml 中声明了 `<provider android:authorities="com.mindspore.segmentation.fileprovider">`
  - 但 app 模块的 AndroidManifest.xml 中声明的 authority 是 `com.mindspore.himindspore.fileprovider`
  - 代码中 `FileProvider.getUriForFile()` 使用 `getPackageName() + ".fileprovider"` 解析为 `com.mindspore.segmentation.fileprovider`
  - 由于最终 APK 的 package 是 `com.mindspore.himindspore`，实际注册的 provider authority 是 `com.mindspore.himindspore.fileprovider`，导致 URI 生成失败
- **修复方案**：
  1. 从 segmentation 模块的 AndroidManifest.xml 中**移除** FileProvider 声明（app 模块已有全局 FileProvider）
  2. 在 `SegmentationMainActivity.java` 中硬编码正确的 authority：
     ```java
     private static final String FILE_PROVIDER_AUTHORITY = "com.mindspore.himindspore.fileprovider";
     ```
  3. `openCamera()` 方法中使用 `FILE_PROVIDER_AUTHORITY` 替代 `getPackageName() + ".fileprovider"`
  4. 添加 URI 权限标志：`intent.addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION | Intent.FLAG_GRANT_READ_URI_PERMISSION)`
  5. 添加 `intent.resolveActivity()` 检查，防止无相机应用时崩溃
  6. `showOriginCamera()` 方法增加 null 检查和异常处理
- **修改文件**：
  - `segmentation/src/main/AndroidManifest.xml` — 移除 FileProvider 声明
  - `segmentation/src/main/java/com/mindspore/segmentation/SegmentationMainActivity.java` — 修复 authority 和异常处理

**修复后编译**
- [x] `./gradlew assembleDebug` → **BUILD SUCCESSFUL in 10s** ✅
- [x] APK 生成：`app/build/outputs/apk/debug/app-debug.apk` (131MB)
- [ ] **待测试**：用户通过微信传输 APK 到手机安装后验证

---

#### 2026-06-22 第二轮修复：相机 + 多模型支持

**问题 1：相机拍照后仍无法显示**

- **根因**：之前修复方案有误，每个模块需要自己的 FileProvider，而非依赖 app 模块的
- **正确方案**：
  1. **恢复** segmentation 模块的 FileProvider 声明（`com.mindspore.segmentation.fileprovider`）
  2. Activity 中使用 `com.mindspore.segmentation.fileprovider` 作为 authority
  3. 添加详细日志以便调试
- **修改文件**：
  - `segmentation/src/main/AndroidManifest.xml` — 恢复 FileProvider
  - `SegmentationMainActivity.java` — 修正 authority，增加日志

**问题 2：分割效果仍然不理想**

- **根因**：官方 DeepLabV3 模型 IoU 只有 0.58，效果本身有限
- **解决方案**：添加第二个模型 **segment_model.ms**（人像分割专用）
  - 来源：`https://download.mindspore.cn/model_zoo/official/lite/mobile_segment_lite/segment_model.ms`
  - 大小：19.6MB
  - 特点：专门针对人像分割优化，效果更好
- **实现**：
  - 修改 `download.gradle` 自动下载两个模型
  - 重写 `SegmentationModelExecutor` 支持多模型切换
  - 添加模型选择 UI（RadioGroup）
- **修改文件**：
  - `segmentation/download.gradle` — 下载两个模型
  - `SegmentationModelExecutor.java` — 支持模型切换
  - `activity_segmentation_main.xml` — 添加模型选择 UI
  - `SegmentationMainActivity.java` — 模型切换逻辑

**编译结果**
- [x] `./gradlew assembleDebug` → **BUILD SUCCESSFUL in 28s** ✅
- [x] APK：`app/build/outputs/apk/debug/app-debug.apk` (150MB)
- [x] 模型文件：`deeplabv3.ms` (19.6MB) + `segment_model.ms` (19.6MB)

---

#### 2026-06-22 第三轮修复：移除不兼容模型 + 版本号管理

**问题：segment_model.ms 模型解析错误**

- **根因**：`segment_model.ms` (19.6MB) 与 MindSpore Lite 1.1.0 不兼容，需要更新版本
- **解决方案**：移除该模型，只保留 DeepLabV3
  - `mobile_segment.ms` (2.7MB) 是另一个轻量模型，但也可能存在兼容性问题
  - 暂时只使用 DeepLabV3，待后续研究如何量化提升效果
- **修改文件**：
  - `segmentation/download.gradle` — 移除 segment_model 下载
  - `SegmentationModelExecutor.java` — 移除模型切换逻辑
  - `SegmentationMainActivity.java` — 简化代码
  - `activity_segmentation_main.xml` — 移除模型选择 UI

**新增：版本号管理**

- **目的**：避免 APK 覆盖，便于追踪问题
- **实现**：
  - `versionCode`: 3
  - `versionName`: "1.2.0-segmentation"
  - APK 输出文件名：`MindSporeApp_{versionName}_{buildType}.apk`
- **修改文件**：`app/build.gradle`

**编译结果**
- [x] `./gradlew assembleDebug` → **BUILD SUCCESSFUL in 7s** ✅
- [x] APK：`MindSporeApp_1.2.0-segmentation_debug.apk` (127MB)

---

## 版本历史

| 版本 | APK 文件名 | 大小 | 说明 |
|------|-----------|------|------|
| 1.0.0 | app-debug.apk | — | 原始版本 |
| 1.1.0 | app-debug.apk | 131MB | 首次添加语义分割模块 |
| 1.2.0-segmentation | MindSporeApp_1.2.0-segmentation_debug.apk | 127MB | 修复相机 FileProvider，移除不兼容模型 |

---

## 重要决策记录
- 2026-06-15: 初始化项目分析，选定 DeepLabV3 语义分割模型作为新增功能
- 2026-06-15: 策略确定为"先用原始模型完成功能，功能跑通后再尝试量化"
- 2026-06-15: 官方 deeplabv3.ms 验证可下载（18.7MB），无官方量化版
- 2026-06-17: 选择安装 Rosetta 2 解决 NDK 兼容性问题（而非升级 NDK 版本）
- 2026-06-22: 预处理归一化从简单 [0,1] 改为 ImageNet mean/std，提升分割精度
- 2026-06-22: FileProvider authority 硬编码为 app 模块的 authority，移除 segmentation 模块多余的 provider 声明

## 已知问题
1. 模型只能在 ARM 架构手机运行，x86 模拟器无法加载
2. 舞蹈梦工厂页面横屏显示不全（已隐藏入口）
3. Quick Start 网页内容已失效
4. 智能写诗页面为空（已隐藏入口）
5. custommodel 模块推理为模拟，未真正调用 MindSpore
6. mindsporelibrary 目录下缺少 AAR 文件（需首次构建时下载）
7. NDK 21.3.6528147 不支持 Apple Silicon，需安装 Rosetta 2（已解决）
8. **待验证**：ImageNet 归一化修复后分割效果是否改善
9. **待验证**：FileProvider authority 修复后相机拍照是否正常显示

## 待办事项
- [ ] 用户测试修复后的 APK（微信传输安装）
- [ ] 语义分割子页面添加模型选择功能（用户提出的需求）
- [ ] deeplabv3.ms 模型量化（需在 Windows PC 上使用 converter_lite 工具）
- [ ] 可选加分项：实时相机分割 / 点击高亮类别
