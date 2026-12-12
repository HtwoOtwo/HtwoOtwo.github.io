---
title: ComfyUI 自定义节点开发实践
date: 2025-02-27
description: 从输入输出类型定义到节点注册，完整拆解 ComfyUI 自定义节点编写方法。
---

# ComfyUI 自定义节点开发实践

<div class="gz-meta">2025-02-27 · 扩散与多模态</div>

ComfyUI是一个强大的AI绘画工具，但是ComfyUI能做的不止于此，它本质上是一个工作流处理框架。一个工作流由各样节点组成，节点与节点只要定义好输入输出，就能互相连接。下面我将通过自定义节点的方式讲述，ComfyUI的基本原理。这里我选择一个与AI绘画基本无关的目标检测方向作为本次自定义节点的主题。首先介绍节点的基本原理。

## 基本原理

```python
class CustomNode:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {"a": ("INT", {"default": 0}), "b": ("INT", {"default": 0})},
            "optional": {"c": ("INT", {"default": 0})},
        }

    RETURN_TYPES = ("INT",)
    CATEGORY = "MyNodes/Operation"
    FUNCTION = "func"

    def func(self, a: int, b: int, c: int=0):
        return (a + b + c,)
```

![自定义节点](/images/%E8%87%AA%E5%AE%9A%E4%B9%89%E8%8A%82%E7%82%B9.png)

这是一个完整的可运行的节点，他包括了几个必要部分：

- def INPUT_TYPES(s): 这是一个类方法，定义了节点需要的输入，包括了输入的类型，是否必须（required）或者可选（optional），输入由字典表示规则为：{”name”: (type, {behavor})}, behavor表达了该变量的一些行为，一般和变量类型绑定，有固定键值。
- RETURN_TYPES：返回的类型，这里只是个名字不是什么特殊类型，但如果想要让下个节点能够接上，那么下个节点的名字得保持一致。
- CATEGORY：节点的类型，方便在节点库中查询。
- FUNCTION：处理函数，定义了该节点的处理逻辑和返回值。它的输入由INPUT_TYPES确定

我们知道如果需要使用custom nodes, 一般都是git clone到ComfyUI的custom_nodes文件夹内。那么ComfyUI又是如何识别到这些节点的呢，这里就必须介绍ComfyUI的节点注册机制了。我们需要主备一个`__init__.py`文件。这个文件使你的项目成为一个可引入的python包。`__init__.py`文件中必须声明`NODE_CLASS_MAPPINGS`常量，这个字典声明了`节点名称: 节点的python模块`。还有`NODE_DISPLAY_NAME_MAPPINGS`声明了`节点名称: 节点描述`。可以用以下代码快速且通用地实现：

```python
import importlib
import inspect

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

nodes_filename = "custom_nodes"
module = importlib.import_module(f".{nodes_filename}", package=__name__)
for name, cls in inspect.getmembers(module, inspect.isclass):
    if cls.__module__ == module.__name__:
        name = name.replace("_", " ")

        node = f"[Custom] {name}" # [...] 类似namespace，避免同名节点无法正常识别，除非出现同名一般不会显示其中内容
        disp = f"{name}"

        NODE_CLASS_MAPPINGS[node] = cls
        NODE_DISPLAY_NAME_MAPPINGS[node] = disp
__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']
```

由于我们在节点中设置了`CATEGORY = "MyNodes/Operation"`所以我们就可以在节点库中轻松导航到该节点。

![节点列表导航](/images/%E8%8A%82%E7%82%B9%E5%88%97%E8%A1%A8.png)

## 目标检测案例

### 加载模型

```python
class UltralyticsModelLoader:
    @classmethod
    def INPUT_TYPES(s):
        models_dir = "models/ultralytics"  # Update with the appropriate directory
        files = []
        for root, dirs, filenames in os.walk(models_dir):
            for filename in filenames:
                if filename.endswith(".pt"):
                    relative_path = os.path.relpath(
                        os.path.join(root, filename), models_dir
                    )
                    files.append(relative_path)
        return {"required": {"model_path": (sorted(files), {"model_upload": True})}}

    CATEGORY = "MyNodes/Model"
    RETURN_TYPES = ("ULTRALYTICS_MODEL",)
    FUNCTION = "load_model"

    def load_model(self, model_path):
        model_full_path = os.path.join(
            "models/ultralytics", model_path
        )  # Update with the appropriate directory
        model = YOLO(model_full_path)
        return (model,)
```

这里的ULTRALYTICS_MODEL并不是定义的特殊类型，只要名字保持一致就能和其他节点连接，例如下面的UltralyticsInference节点。

### 模型推理

```python
class UltralyticsInference:
    # ref: "https://github.com/kadirnar/ComfyUI-YOLO/blob/8c7d8fd0e5eaa5569f04be1e8f4219801d682624/nodes.py#L817C1-L874C78"
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("ULTRALYTICS_MODEL",),
                "image": ("IMAGE",),
            },
            "optional": {
                "conf": ("FLOAT", {"default": 0.25, "min": 0, "max": 1, "step": 0.01}),
                "iou": ("FLOAT", {"default": 0.7, "min": 0, "max": 1, "step": 0.01}),
                "height": ("INT", {"default": 640, "min": 64, "max": 1280, "step": 32}),
                "width": ("INT", {"default": 640, "min": 64, "max": 1280, "step": 32}),
                "device": (["cuda:0", "cpu"],),
                "half": ("BOOLEAN", {"default": False}),
                "augment": ("BOOLEAN", {"default": False}),
                "agnostic_nms": ("BOOLEAN", {"default": False}),
                "classes": ("STRING", {"default": "None"}),
            },
        }

    RETURN_TYPES = (
        "ULTRALYTICS_RESULTS",
        "IMAGE",
        "BOXES",
        "MASKS",
        "PROBABILITIES",
        "KEYPOINTS",
        "OBB",
        "LABELS",
    )
    FUNCTION = "inference"
    CATEGORY = "MyNodes/Model"

    def inference(
        self,
        model,
        image,
        conf=0.25,
        iou=0.7,
        height=640,
        width=640,
        device="cuda:0",
        half=False,
        augment=False,
        agnostic_nms=False,
        classes=None,
    ):
        if classes == "None":
            class_list = None
        else:
            class_list = [int(cls.strip()) for cls in classes.split(",")]

        if image.shape[0] > 1:
            batch_size = image.shape[0]
            results = []
            for i in range(batch_size):
                yolo_image = image[i].unsqueeze(0).permute(0, 3, 1, 2)
                result = model.predict(
                    yolo_image,
                    conf=conf,
                    iou=iou,
                    imgsz=(height, width),
                    device=device,
                    half=half,
                    augment=augment,
                    agnostic_nms=agnostic_nms,
                    classes=class_list,
                )
                results.append(result)

            boxes = [result[0].boxes.xywh for result in results]
            masks = [result[0].masks for result in results]
            probs = [result[0].probs for result in results]
            keypoints = [result[0].keypoints for result in results]
            obb = [result[0].obb for result in results]
            labels = [result[0].boxes.cls.cpu().tolist() for result in results]

        else:
            yolo_image = image.permute(0, 3, 1, 2)
            results = model.predict(
                yolo_image,
                conf=conf,
                iou=iou,
                imgsz=(height, width),
                device=device,
                half=half,
                augment=augment,
                agnostic_nms=agnostic_nms,
                classes=class_list,
            )

            boxes = results[0].boxes.xywh
            masks = results[0].masks
            probs = results[0].probs
            keypoints = results[0].keypoints
            obb = results[0].obb
            labels = results[0].boxes.cls.cpu().tolist()

        return (results, image, boxes, masks, probs, keypoints, obb, labels,)
```

### 结果可视化

```python
class UltralyticsVisualization:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "results": ("ULTRALYTICS_RESULTS",),
                "image": ("IMAGE",),
                "line_width": ("INT", {"default": 3}),
                "font_size": ("INT", {"default": 1}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "visualize"
    CATEGORY = "MyNodes/Images"

    def visualize(self, image, results, line_width=3, font_size=1, sam=False):
        if image.shape[0] > 1:
            # batch_size = image.shape[0]
            annotated_frames = []
            for result in results:
                for r in result:
                    im_bgr = r.plot(
                        line_width=line_width, font_size=font_size
                    )  # BGR-order numpy array
                    annotated_frames.append(im_bgr)

            tensor_image = torch.stack(
                [
                    torch.from_numpy(np.array(frame).astype(np.float32) / 255.0)
                    for frame in annotated_frames
                ]
            )

        else:
            annotated_frames = []
            for r in results:
                im_bgr = r.plot(
                    line_width=line_width, font_size=font_size
                )  # BGR-order numpy array
                annotated_frames.append(im_bgr)

            tensor_image = torch.stack(
                [
                    torch.from_numpy(np.array(frame).astype(np.float32) / 255.0)
                    for frame in annotated_frames
                ]
            )

        return (tensor_image,)
```

![目标检测工作流](/images/%E7%BB%93%E6%9E%9C.png)
