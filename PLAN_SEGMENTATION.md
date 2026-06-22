# 语义分割模块（DeepLabV3）实现规划

## Context

课程作业要求：在 MindSpore 掌中宝 APP 中新增一个经过压缩/量化的模型调用和展示功能。当前 APP 已有图像分类(MobileNetV2)、目标检测(SSD)、风格迁移(Style Transfer)、HMS ML Kit 功能，需要新增一个不重复的功能。

**选择 DeepLabV3 语义分割的理由**：
- MindSpore 官方提供现成 .ms 模型（已验证 URL 可访问，18.7MB）
- 不与现有功能重复（HMS 的 Portrait Segmentation 是人像抠图，DeepLabV3 是 21 类语义分割，技术栈不同）
- 展示效果好：输入图片 → 输出彩色像素级分割图，视觉冲击力强
- 可使用 Java API 集成（无需写 C++ 代码），开发效率高
- 可通过 MindSpore converter_lite 工具做训练后量化，满足"压缩和量化"要求

## 关键验证结论

| 项目 | 结论 |
|------|------|
| 模型 URL | `https://download.mindspore.cn/model_zoo/official/lite/deeplabv3_lite/deeplabv3.ms` ✅ 200 OK, 18.7MB |
| 量化版 URL | 官方无 `deeplabv3_quant.ms`，需自行用 converter_lite 量化（功能完成后尝试） |
| 模型规格 | 输入: 1×257×257×3 (float32)，输出: 1×257×257×21 (21 类 VOC 类别) |
| 集成方式 | Java API（参考 StyleTransferModelExecutor），无需 JNI/C++ |
| MindSpore Lite 版本 | 1.1.0（与项目现有 AAR 一致） |

## 风险与应对

**风险 1：量化后模型在 MindSpore Lite 1.1.0 上不兼容**
- 应对：如果 converter_lite 量化失败，使用原始 deeplabv3.ms（18.7MB 本身已经适合手机部署），在演示时说明量化过程和原理即可

**风险 2：模型输入输出 shape 需运行时确认**
- 应对：在 ModelExecutor 中添加日志打印输入输出 tensor 的 shape，首次运行时验证

**风险 3：21 类 VOC 颜色映射需要准确**
- 应对：使用标准的 PASCAL VOC 21 类颜色表，这是公开的固定值

## 策略

**先用原始模型完成功能**，确保可跑通后再尝试 converter_lite 做训练后量化。

## 实施步骤（共 7 步）

### Step 1: 模型准备

**目标**：获取 deeplabv3.ms 模型文件

**具体操作**：
1. 下载 `deeplabv3.ms` 到 `segmentation/src/main/assets/model/` 目录
2. 创建 `download.gradle` 自动下载模型（参考 imageObject/download.gradle）
3. 量化版模型在功能跑通后尝试用 converter_lite 生成

**产出**：`segmentation/src/main/assets/model/deeplabv3.ms`

---

### Step 2: 创建 segmentation 模块骨架

**目标**：建立 Android Library 模块，可被 app 引用

**具体操作**：
1. 创建 `segmentation/` 目录，包含：
   ```
   segmentation/
   ├── build.gradle
   ├── download.gradle
   ├── src/main/
   │   ├── AndroidManifest.xml
   │   ├── assets/model/deeplabv3.ms
   │   ├── java/com/mindspore/segmentation/
   │   │   ├── SegmentationMainActivity.java
   │   │   ├── SegmentationModelExecutor.java
   │   │   ├── BitmapUtils.java
   │   │   └── VOCColorTable.java
   │   └── res/
   │       ├── layout/activity_segmentation_main.xml
   │       ├── menu/menu_setting_app.xml
   │       └── values/strings.xml
   ```

2. `build.gradle` 参照 styletransfer 模块：
   - `plugins { id 'com.android.library' }`
   - compileSdkVersion 30, minSdkVersion 21
   - `aaptOptions { noCompress "ms" }`
   - 依赖 `:common`, `:customView`, `:mindsporelibrary`
   - ARouter 配置
   - `apply from: 'download.gradle'`

3. `AndroidManifest.xml` 声明 Activity

4. 在 `settings.gradle` 添加 `include ':segmentation'`

5. 在 `app/build.gradle` 添加 `implementation project(':segmentation')`

**产出**：可编译的空模块

---

### Step 3: 编写 SegmentationModelExecutor（核心推理逻辑）

**目标**：封装 DeepLabV3 模型加载、推理、后处理逻辑

**参考**：`styletransfer/StyleTransferModelExecutor.java` 的 Java API 模式

**核心代码逻辑**：
```java
public class SegmentationModelExecutor {
    // 模型输入尺寸: DeepLabV3 标准为 257×257
    private static final int INPUT_SIZE = 257;
    private static final int NUM_CLASSES = 21;

    private MSConfig msConfig;
    private LiteSession session;
    private Model model;

    public void init(Context context) {
        // 1. 加载模型
        model = new Model();
        model.loadModel(context, "model/deeplabv3.ms");

        // 2. 配置 CPU 推理
        msConfig = new MSConfig();
        msConfig.init(DeviceType.DT_CPU, 4, CpuBindMode.MID_CPU);

        // 3. 创建 Session 并编译图
        session = new LiteSession();
        session.init(msConfig);
        session.compileGraph(model);
        model.freeBuffer();
    }

    public Bitmap execute(Bitmap inputBitmap) {
        // 1. 预处理：resize 到 257×257，归一化
        // 2. 设置输入 tensor
        // 3. runGraph()
        // 4. 获取输出 tensor (1×257×257×21)
        // 5. 后处理：argmax → 颜色映射 → 生成彩色分割 Bitmap
    }
}
```

**预处理**：
- Bitmap resize 到 257×257
- 像素值归一化到 [0, 1]
- 转为 ByteBuffer (NHWC 格式)

**后处理**（关键）：
- 输出 shape: [1, 257, 257, 21] 或 [1, 21, 257, 257]
- 对每个像素位置取 argmax 得到类别索引 (0-20)
- 用 VOCColorTable 将类别索引映射为 RGB 颜色
- 生成 257×257 的彩色分割 Bitmap
- Resize 回原图尺寸用于展示

**产出**：`SegmentationModelExecutor.java`

---

### Step 4: 编写 VOCColorTable 颜色映射

**目标**：将 21 类分割结果映射为可视化颜色

**21 类 PASCAL VOC 标准类别与颜色**：
```
0: background     (0,0,0)
1: aeroplane      (128,0,0)
2: bicycle        (0,128,0)
3: bird           (128,128,0)
4: boat           (0,0,128)
5: bottle         (128,0,128)
6: bus            (0,128,128)
7: car            (128,128,128)
8: cat            (64,0,0)
9: chair          (192,0,0)
10: cow           (64,128,0)
11: diningtable   (192,128,0)
12: dog           (64,0,128)
13: horse         (192,0,128)
14: motorbike     (64,128,128)
15: person        (192,128,128)
16: pottedplant   (0,64,0)
17: sheep         (128,64,0)
18: sofa          (0,192,0)
19: train         (128,192,0)
20: tvmonitor     (0,64,128)
```

**产出**：`VOCColorTable.java` — 静态颜色数组和类别名称数组

---

### Step 5: 编写 Activity 和 UI 布局

**目标**：提供用户交互界面

**Activity 功能**：
- 选择图片（相册/拍照）
- 点击执行分割
- 显示原始图片和分割结果（并排或叠加）
- 显示耗时信息和检测到的类别列表
- 帮助说明弹窗

**布局设计** (`activity_segmentation_main.xml`)：
```
┌─────────────────────────┐
│  Toolbar: 语义分割       │
├─────────────────────────┤
│                         │
│   [原图]  [分割结果]     │  ← 左右并排或上下两个 ImageView
│                         │
├─────────────────────────┤
│ [相册] [拍照] [执行] [叠加] │  ← 功能按钮行
├─────────────────────────┤
│ 检测类别: person, car... │  ← TextView 显示结果
│ 耗时: 123ms             │
└─────────────────────────┘
```

**叠加模式**：将原图与彩色分割图半透明叠加，视觉效果更好

**产出**：`SegmentationMainActivity.java` + 布局 XML + strings.xml

---

### Step 6: 注册路由与添加入口

**目标**：让用户从主页面进入语义分割功能

**修改文件**：

1. **VisionFragment.java** (`app/.../ui/experience/VisionFragment.java`)
   - 在 `onViewCreated` 中添加 `btn_segmentation_mindspore` 的点击监听
   - 在 `onClick` switch 中添加路由跳转：`ARouter.getInstance().build("/segmentation/SegmentationMainActivity").navigation()`

2. **fragment_vision.xml** (`app/.../res/layout/fragment_vision.xml`)
   - 在"高级区·视觉图像技术"Flow 中添加新按钮 `btn_segmentation_mindspore`

3. **strings.xml** (`app/.../res/values/strings.xml`)
   - 添加 `<string name="title_segmentation_mindspore">Semantic Segmentation</string>`

**产出**：主页面可点击进入语义分割功能

---

### Step 7: 编译、部署、测试、调优

**目标**：确保功能在 ARM 手机上正常运行

**测试流程**：
1. `./gradlew assembleDebug` 编译
2. `./gradlew installDebug` 安装到 ARM 手机
3. 打开 APP → 体验 → 点击"语义分割"
4. 选择一张包含人物/车辆/动物的图片
5. 点击执行 → 验证：
   - 推理是否成功（无 crash）
   - 分割图是否合理（人物区域为对应颜色）
   - 耗时是否在可接受范围（<500ms）
   - 叠加模式显示是否正常

**调优要点**：
- 如果输出 shape 不是预期的 [1,257,257,21]，需要根据实际 tensor shape 调整后处理逻辑
- 如果分割效果差，可能需要调整预处理参数（归一化均值/标准差）
- 如果内存不足，可以降低输入分辨率或限制图片大小

**产出**：可演示的完整功能

---

## 文件修改清单

| 操作 | 文件路径 | 说明 |
|------|---------|------|
| **新建** | `segmentation/build.gradle` | 模块构建配置 |
| **新建** | `segmentation/download.gradle` | 模型自动下载 |
| **新建** | `segmentation/src/main/AndroidManifest.xml` | 声明 Activity |
| **新建** | `segmentation/src/main/assets/model/deeplabv3.ms` | 模型文件 |
| **新建** | `segmentation/src/main/java/.../SegmentationMainActivity.java` | 主 Activity |
| **新建** | `segmentation/src/main/java/.../SegmentationModelExecutor.java` | 推理引擎 |
| **新建** | `segmentation/src/main/java/.../VOCColorTable.java` | 颜色映射表 |
| **新建** | `segmentation/src/main/java/.../BitmapUtils.java` | 图片工具 |
| **新建** | `segmentation/src/main/res/layout/activity_segmentation_main.xml` | 布局 |
| **新建** | `segmentation/src/main/res/menu/menu_setting_app.xml` | 菜单 |
| **新建** | `segmentation/src/main/res/values/strings.xml` | 字符串 |
| **修改** | `settings.gradle` | 添加 `include ':segmentation'` |
| **修改** | `app/build.gradle` | 添加 `implementation project(':segmentation')` |
| **修改** | `app/.../ui/experience/VisionFragment.java` | 添加按钮和路由 |
| **修改** | `app/.../res/layout/fragment_vision.xml` | 添加入口按钮 |
| **修改** | `app/.../res/values/strings.xml` | 添加字符串资源 |

## 可复用的现有代码

| 来源 | 文件 | 复用内容 |
|------|------|---------|
| styletransfer | `StyleTransferModelExecutor.java` | MSConfig/Model/LiteSession 的初始化模式 |
| styletransfer | `StyleMainActivity.java` | Activity 结构（选图/拍照/执行流程） |
| styletransfer | `activity_main_style.xml` | 布局参考（Toolbar + ImageView + 按钮行） |
| custommodel | `CustomModelExecutor.java` | 图片预处理（resize + ByteBuffer 转换） |
| common | `Utils.java` | 通用工具方法 |
| customView | `NoticeDialog` | 帮助弹窗组件 |
| imageObject | `download.gradle` | 模型自动下载脚本模式 |

## 后续：量化尝试（功能完成后再做）

**重要前提**：MindSpore Lite converter_lite 工具仅支持 Linux 和 Windows，**不支持 macOS**。量化需在 Windows 电脑上操作。

### 量化流程

1. 在 Windows 电脑上使用 converter_lite 对 deeplabv3.ms 做训练后量化
2. 输出量化后的 `deeplabv3_quant.ms` 文件（约 5MB）
3. 将量化模型拷回 Mac，放入 assets 目录

### 量化后的可选功能

量化成功后，可在 APP 中增加以下功能（二选一或并存）：

| 功能 | 实现方式 | 演示效果 |
|------|---------|---------|
| **模型切换** | 设置项或按钮切换原始/量化模型 | 对比推理速度和分割效果 |
| **启动时选择** | APP 启动时弹窗选择使用哪个模型 | 展示量化后仍能正常工作 |
| **对比展示** | 同一张图分别用两个模型推理，左右对比 | 直观展示量化前后差异 |

### 代码层面的准备

为方便后续接入量化模型，ModelExecutor 中预留：

```java
// 支持动态切换模型路径
public void loadModel(String modelPath) {
    // modelPath 可以是 "model/deeplabv3.ms" 或 "model/deeplabv3_quant.ms"
}
```

Activity 中可增加模型选择 UI（注释掉，量化成功后再启用）。

---

## 时间估算（AI 辅助下你需投入的时间）

| 步骤 | 你需要做的事 | 预计耗时 |
|------|-------------|---------|
| Step 1 模型下载 | 确认网络、等待下载 | 5-10 min |
| Step 2 模块骨架 | 无（AI 生成） | 0 min |
| Step 3 推理引擎 | 无（AI 生成） | 0 min |
| Step 4 颜色映射 | 无（AI 生成） | 0 min |
| Step 5 Activity+UI | 可能调整布局细节 | 10-20 min |
| Step 6 路由注册 | 无（AI 生成） | 0 min |
| Step 7 编译部署 | 跑编译、贴报错、手机测试、贴 logcat | 30-90 min |
| 量化尝试（可选） | 在 Windows 电脑上安装 converter_lite、执行量化、拷回模型 | 1-2 小时 |

### 按场景总计

| 场景 | 预计总耗时 |
|------|-----------|
| 顺利（一次编译通过、推理正确） | 0.5-1 小时 |
| 一般（有编译问题 + 1-2 轮调参） | 1-2 小时 |
| 不顺利（tensor shape 不对、多轮调试） | 2-3 小时 |
| 加上量化尝试 | 再加 0.5-1.5 小时 |

### 你的核心操作

基本就是一个循环：**AI 生成代码 → 你跑编译 → 有错贴给 AI → AI 修复 → 你再编译 → 装手机测试 → 贴 logcat → AI 调参 → 你再测**

思考和分析由 AI 完成，你主要负责"跑命令 + 贴结果"。

---

## 演示视频拍摄指南（对应评分项：展示度 20%）

演示视频是评分的直接证据，建议按以下流程拍摄：

### 视频结构（建议时长 1-2 分钟）

1. **开场（5秒）**
   - APP 首页展示
   - 点击进入"语义分割"功能

2. **选图（10秒）**
   - 从相册选择一张内容丰富的照片（建议包含人物、车、动物等多种类别）
   - 或现场拍照演示

3. **推理过程（5秒）**
   - 显示 loading 动画
   - 显示推理耗时（如"推理耗时 234ms"）

4. **结果展示（30秒，重点）**
   - 原图 vs 分割图左右对比
   - **叠加模式展示**（半透明叠加，视觉效果更好）
   - 显示检测到的类别列表（如"检测到：person, car, dog"）

5. **量化对比（15秒，加分项）**
   - 原始模型 18.7MB vs 量化后 ~5MB（如有）
   - 推理速度对比

### 展示亮点设计

| 亮点 | 实现方式 | 效果 |
|------|---------|------|
| 彩色分割图 | VOCColorTable 21 类颜色映射 | 直观展示分割效果 |
| 叠加模式 | 原图与分割图半透明叠加 | 清晰看到分割边界是否准确 |
| 耗时显示 | 推理前后计时 | 证明模型可实时部署 |
| 类别列表 | 解析分割结果统计出现的类别 | 展示模型识别能力 |
| 量化对比（可选） | 模型大小 + 推理速度对比 | 响应"压缩和量化"要求 |

### 拍摄建议

- 使用另一台手机录屏，避免录屏软件影响性能
- 准备 2-3 张不同场景的测试图片（室内/室外、人物/动物/车辆）
- 提前测试确保功能稳定，避免演示时出 bug

---

## 复杂度加分项（备选，功能完成后再决定是否实施）

当前方案复杂度中等，以下为可选的加分项，**在基础功能稳定后再评估是否需要**：

### 备选 1：实时相机分割

**描述**：打开相机实时预览，每一帧都进行分割并叠加显示

| 项目 | 内容 |
|------|------|
| 复杂度提升 | 高（涉及相机帧回调、实时推理、性能优化） |
| 额外工作量 | 中等（参考 imageObject 的 ObjectCameraActivity） |
| 风险 | 可能卡顿，影响演示效果；手机性能要求高 |
| 适用场景 | 如果演示时基础功能太简单，可加此功能展示"实时性" |

### 备选 2：分割结果编辑（点击类别高亮）

**描述**：分割完成后，点击类别名称（如"person"），对应的分割区域高亮显示

| 项目 | 内容 |
|------|------|
| 复杂度提升 | 中（涉及触摸事件、区域绘制、交互逻辑） |
| 额外工作量 | 小（主要是 UI 交互逻辑） |
| 风险 | 低，不影响核心功能 |
| 适用场景 | 如果演示时间充裕，可加此功能提升交互性 |

### 决策原则

1. **先完成基础功能**（7 步），确保可演示、可提交
2. 基础功能稳定后，根据剩余时间决定是否加分项
3. 如果时间紧张，**不加分项也可接受**（语义分割本身已有足够复杂度）
4. 优先选择"备选 2"（类别高亮），风险更低
