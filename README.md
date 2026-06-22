# MindSpore 掌中宝 APP

基于 MindSpore Lite 框架的 Android 深度学习推理演示应用，展示图像分类、目标检测、语义分割等多种 AI 模型能力。

## 功能模块

| 模块 | 功能 | 模型 | 说明 |
|------|------|------|------|
| imageObject | 图像分类 | MobileNetV2 | 1000 类图像分类 |
| imageObject | 目标检测 | SSD MobileNetV2 | 目标检测与定位 |
| styletransfer | 风格迁移 | Style Transfer | 艺术风格迁移 |
| **segmentation** | **语义分割** | **DeepLabV3** | **21 类语义分割（本次新增）** |
| hms | HMS ML Kit | - | 图像分割、OCR、手势识别等 |

## 新增功能：语义分割（DeepLabV3）

本次作业在原有代码基础上新增了**语义分割模块**，基于 DeepLabV3 模型实现 21 类 PASCAL VOC 语义分割。

### 支持的分割类别（21 类）

背景、飞机、自行车、鸟、船、瓶子、公交车、汽车、猫、椅子、牛、餐桌、狗、马、摩托车、人、盆栽植物、羊、沙发、火车、电视

### 技术实现

- **模型**: DeepLabV3 (19.6MB)
- **框架**: MindSpore Lite 1.1.0 Java API
- **输入**: 257×257 RGB 图像
- **输出**: 像素级语义分割掩码
- **预处理**: ImageNet 标准化 (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

### 新增文件

```
segmentation/
├── build.gradle                      # 模块构建配置
├── download.gradle                   # 模型自动下载脚本
├── src/main/
│   ├── AndroidManifest.xml           # 清单文件
│   ├── assets/model/
│   │   └── deeplabv3.ms              # DeepLabV3 模型文件
│   └── java/com/mindspore/segmentation/
│       ├── SegmentationMainActivity.java    # 主 Activity
│       ├── SegmentationModelExecutor.java   # 模型推理引擎
│       ├── SegmentationResult.java          # 结果封装类
│       ├── VOCColorTable.java               # 21 类颜色映射
│       └── BitmapUtils.java                 # 图像处理工具
```

### 修改文件

- `settings.gradle` - 添加 segmentation 模块
- `app/build.gradle` - 添加 segmentation 依赖
- `app/.../VisionFragment.java` - 添加功能入口按钮
- `app/.../fragment_vision.xml` - 添加入口按钮 UI

## 构建与运行

### 环境要求

- Android Studio 3.2+
- Android SDK 21-30
- JDK 1.8
- NDK 21.3.6528147
- **注意**: 模型只能在 ARM 架构手机上运行，x86 模拟器无法加载

### 构建步骤

```bash
# 克隆仓库
git clone <repository-url>

# 进入项目目录
cd Mindspore_inhand_zhangqi

# 构建项目（首次构建会自动下载模型）
./gradlew assembleDebug

# 安装到连接的 ARM 手机
./gradlew installDebug
```

### APK 输出

构建完成后，APK 位于：
```
app/build/outputs/apk/debug/MindSporeApp_1.2.0-segmentation_debug.apk
```

## 使用说明

1. 打开 APP，点击「高级区」中的「Semantic Segmentation」
2. 选择图片（相册或拍照）
3. 点击「执行」按钮进行语义分割
4. 查看分割结果，可点击「叠加」查看原图与掩码叠加效果

## 项目结构

```
.
├── app/                    # 主应用模块
├── common/                 # 公共工具类
├── customView/             # 自定义 UI 组件
├── mindsporelibrary/       # MindSpore Lite AAR
├── imageObject/            # 图像分类 + 目标检测
├── styletransfer/          # 风格迁移
├── segmentation/           # 语义分割（新增）
├── hms/                    # HMS ML Kit 功能
├── dance/                  # 舞蹈骨骼检测
└── custommodel/            # 自定义模型
```

## 技术栈

- Android SDK 21-30
- Java 8
- MindSpore Lite 1.1.0
- ARouter (跨模块路由)
- Gradle 7.5 + AGP 7.4.2

## 已知问题

1. 模型只能在 ARM 架构手机运行，x86 模拟器无法加载
2. 舞蹈梦工厂页面横屏显示不全
3. Quick Start 网页内容已失效
4. 智能写诗页面为空

## 参考资料

- [MindSpore Lite 官方文档](https://www.mindspore.cn/lite/docs/zh-CN/r1.1/index.html)
- [DeepLabV3 模型说明](https://www.mindspore.cn/doc/note/en/r1.1/image_segmentation_lite.html)

## License

Apache License 2.0
