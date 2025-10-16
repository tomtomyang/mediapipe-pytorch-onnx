import torch
import torch.onnx
import numpy as np
from blazeface import BlazeFace
from blazehand_landmark import BlazeHandLandmark
from blazepalm import BlazePalm
import onnx
import onnxruntime as ort

def export_blazeface_to_onnx(back_model=False, output_path=None):
    """
    将BlazeFace模型导出为ONNX格式
    
    Args:
        back_model: 是否使用back model (True: 256x256, False: 128x128)
        output_path: 输出文件路径
    """
    
    # 1. 初始化模型
    print(f"=== 导出 {'Back' if back_model else 'Front'} BlazeFace 模型到ONNX ===")
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = BlazeFace(back_model=back_model).to(device)
    
    # 2. 加载预训练权重
    if back_model:
        model.load_weights("blazefaceback.pth")
        input_size = 256
        model_name = "blazeface_back"
    else:
        model.load_weights("blazeface.pth")
        input_size = 128
        model_name = "blazeface_front"
    
    if output_path is None:
        output_path = f"{model_name}.onnx"
    
    # 3. 设置为评估模式
    model.eval()
    
    # 4. 创建示例输入
    dummy_input = torch.randn(1, 3, input_size, input_size, device=device)
    print(f"示例输入形状: {dummy_input.shape}")
    
    # 5. 测试模型输出
    with torch.no_grad():
        torch_output = model(dummy_input)
    
    print(f"PyTorch输出形状:")
    print(f"  out[0] (回归): {torch_output[0].shape}")
    print(f"  out[1] (分类): {torch_output[1].shape}")
    
    # 6. 导出到ONNX
    print("开始导出ONNX...")
    
    torch.onnx.export(
        model,                          # 模型
        dummy_input,                    # 示例输入
        output_path,                    # 输出路径
        export_params=True,             # 导出参数
        opset_version=9,               # ONNX操作集版本
        do_constant_folding=True,       # 常量折叠优化
        input_names=['input'],          # 输入名称
        output_names=['output_0', 'output_1'],  # 输出名称
        # dynamic_axes={
        #     'input': {0: 'batch_size'},     # 动态batch size
        #     'output_0': {0: 'batch_size'},
        #     'output_1': {0: 'batch_size'}
        # }
    )
    
    print(f"✅ 成功导出到: {output_path}")
    
    # 7. 验证ONNX模型
    verify_onnx_model(output_path, dummy_input, torch_output)
    
    return output_path

def verify_onnx_model(onnx_path, dummy_input, torch_output):
    """验证ONNX模型的正确性"""
    
    print("=== 验证ONNX模型 ===")
    
    # 1. 加载ONNX模型
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("✅ ONNX模型格式检查通过")
    
    # 2. 创建ONNX Runtime会话
    ort_session = ort.InferenceSession(onnx_path)
    
    # 3. 准备输入数据
    ort_inputs = {ort_session.get_inputs()[0].name: dummy_input.cpu().numpy()}
    
    # 4. 运行推理
    ort_outputs = ort_session.run(None, ort_inputs)
    
    # 5. 比较输出
    print("对比PyTorch和ONNX输出:")
    for i, (torch_out, onnx_out) in enumerate(zip(torch_output, ort_outputs)):
        torch_np = torch_out.cpu().numpy()
        diff = np.abs(torch_np - onnx_out).max()
        print(f"  输出 {i}: 最大差异 = {diff}")
        
        if diff < 1e-5:
            print(f"    ✅ 输出 {i} 一致")
        else:
            print(f"    ⚠️ 输出 {i} 存在差异")
    
    # 6. 打印模型信息
    print("\nONNX模型信息:")
    print(f"  输入: {[inp.name for inp in ort_session.get_inputs()]}")
    print(f"  输出: {[out.name for out in ort_session.get_outputs()]}")
    print(f"  输入形状: {[inp.shape for inp in ort_session.get_inputs()]}")
    print(f"  输出形状: {[out.shape for out in ort_session.get_outputs()]}")

def export_blazehand_landmark_to_onnx(output_path=None):
    """
    将BlazeHandLandmark模型导出为ONNX格式
    
    Args:
        output_path: 输出文件路径，默认为 "blazehand_landmark.onnx"
    """
    
    # 1. 初始化模型
    print("=== 导出 BlazeHandLandmark 模型到ONNX ===")
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = BlazeHandLandmark().to(device)
    
    # 2. 加载预训练权重
    model.load_weights("blazehand_landmark.pth")
    input_size = 256  # BlazeHandLandmark 使用 256x256 输入
    
    if output_path is None:
        output_path = "blazehand_landmark.onnx"
    
    # 3. 设置为评估模式
    model.eval()
    
    # 4. 创建示例输入
    dummy_input = torch.randn(1, 3, input_size, input_size, device=device)
    print(f"示例输入形状: {dummy_input.shape}")
    
    # 5. 测试模型输出
    with torch.no_grad():
        torch_output = model(dummy_input)
    
    print(f"PyTorch输出形状:")
    print(f"  hand_flag: {torch_output[0].shape}")      # 手部存在标志
    print(f"  handed: {torch_output[1].shape}")         # 左右手
    print(f"  landmarks: {torch_output[2].shape}")      # 21个关键点 (21, 3)
    
    # 6. 导出到ONNX
    print("开始导出ONNX...")
    
    torch.onnx.export(
        model,                          # 模型
        dummy_input,                    # 示例输入
        output_path,                    # 输出路径
        export_params=True,             # 导出参数
        opset_version=9,               # ONNX操作集版本 (手部模型需要较高版本)
        do_constant_folding=True,       # 常量折叠优化
        input_names=['input'],          # 输入名称
        output_names=['hand_flag', 'handed', 'landmarks'],  # 输出名称
        # dynamic_axes={
        #     'input': {0: 'batch_size'},     # 动态batch size
        #     'hand_flag': {0: 'batch_size'},
        #     'handed': {0: 'batch_size'},
        #     'landmarks': {0: 'batch_size'}
        # }
    )
    
    print(f"✅ 成功导出到: {output_path}")
    
    # 7. 验证ONNX模型
    verify_hand_onnx_model(output_path, dummy_input, torch_output)
    
    return output_path

def verify_hand_onnx_model(onnx_path, dummy_input, torch_output):
    """验证BlazeHandLandmark ONNX模型的正确性"""
    
    print("=== 验证ONNX模型 ===")
    
    # 1. 加载ONNX模型
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("✅ ONNX模型格式检查通过")
    
    # 2. 创建ONNX Runtime会话
    ort_session = ort.InferenceSession(onnx_path)
    
    # 3. 准备输入数据
    ort_inputs = {ort_session.get_inputs()[0].name: dummy_input.cpu().numpy()}
    
    # 4. 运行推理
    ort_outputs = ort_session.run(None, ort_inputs)
    
    # 5. 比较输出
    print("对比PyTorch和ONNX输出:")
    output_names = ['hand_flag', 'handed', 'landmarks']
    for i, (name, torch_out, onnx_out) in enumerate(zip(output_names, torch_output, ort_outputs)):
        torch_np = torch_out.cpu().numpy()
        diff = np.abs(torch_np - onnx_out).max()
        mean_diff = np.abs(torch_np - onnx_out).mean()
        print(f"  {name}: 最大差异={diff:.6f}, 平均差异={mean_diff:.6f}")
        
        if diff < 1e-4:
            print(f"    ✅ {name} 输出一致")
        else:
            print(f"    ⚠️ {name} 存在差异（可能是正常的浮点误差）")
    
    # 6. 打印模型信息
    print("\nONNX模型信息:")
    print(f"  输入: {[inp.name for inp in ort_session.get_inputs()]}")
    print(f"  输出: {[out.name for out in ort_session.get_outputs()]}")
    print(f"  输入形状: {[inp.shape for inp in ort_session.get_inputs()]}")
    print(f"  输出形状: {[out.shape for out in ort_session.get_outputs()]}")

def export_blazepalm_to_onnx(output_path=None):
    """
    将BlazePalm模型导出为ONNX格式
    
    Args:
        output_path: 输出文件路径，默认为 "blazepalm.onnx"
    """
    
    # 1. 初始化模型
    print("=== 导出 BlazePalm 模型到ONNX ===")
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = BlazePalm().to(device)
    
    # 2. 加载预训练权重
    model.load_weights("blazepalm.pth")
    input_size = 256  # BlazePalm 使用 256x256 输入
    
    if output_path is None:
        output_path = "blazepalm.onnx"
    
    # 3. 设置为评估模式
    model.eval()
    
    # 4. 创建示例输入
    dummy_input = torch.randn(1, 3, input_size, input_size, device=device)
    print(f"示例输入形状: {dummy_input.shape}")
    
    # 5. 测试模型输出
    with torch.no_grad():
        torch_output = model(dummy_input)
    
    print(f"PyTorch输出形状:")
    print(f"  回归输出 (r): {torch_output[0].shape}")  # (1, 2944, 18) - bbox + 7 keypoints
    print(f"  分类输出 (c): {torch_output[1].shape}")  # (1, 2944, 1) - 置信度
    
    # 6. 导出到ONNX
    print("开始导出ONNX...")
    
    torch.onnx.export(
        model,                          # 模型
        dummy_input,                    # 示例输入
        output_path,                    # 输出路径
        export_params=True,             # 导出参数
        opset_version=9,               # ONNX操作集版本
        do_constant_folding=True,       # 常量折叠优化
        input_names=['input'],          # 输入名称
        output_names=['regressors', 'classificators'],  # 输出名称
        # dynamic_axes={
        #     'input': {0: 'batch_size'},        # 动态batch size
        #     'regressors': {0: 'batch_size'},
        #     'classificators': {0: 'batch_size'}
        # }
    )
    
    print(f"✅ 成功导出到: {output_path}")
    
    # 7. 验证ONNX模型
    verify_palm_onnx_model(output_path, dummy_input, torch_output)
    
    return output_path

def verify_palm_onnx_model(onnx_path, dummy_input, torch_output):
    """验证BlazePalm ONNX模型的正确性"""
    
    print("=== 验证ONNX模型 ===")
    
    # 1. 加载ONNX模型
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("✅ ONNX模型格式检查通过")
    
    # 2. 创建ONNX Runtime会话
    ort_session = ort.InferenceSession(onnx_path)
    
    # 3. 准备输入数据
    ort_inputs = {ort_session.get_inputs()[0].name: dummy_input.cpu().numpy()}
    
    # 4. 运行推理
    ort_outputs = ort_session.run(None, ort_inputs)
    
    # 5. 比较输出
    print("对比PyTorch和ONNX输出:")
    output_names = ['regressors (bbox+keypoints)', 'classificators (scores)']
    for i, (name, torch_out, onnx_out) in enumerate(zip(output_names, torch_output, ort_outputs)):
        torch_np = torch_out.cpu().numpy()
        diff = np.abs(torch_np - onnx_out).max()
        mean_diff = np.abs(torch_np - onnx_out).mean()
        print(f"  {name}: 最大差异={diff:.6f}, 平均差异={mean_diff:.6f}")
        
        if diff < 1e-4:
            print(f"    ✅ {name} 输出一致")
        else:
            print(f"    ⚠️ {name} 存在差异（可能是正常的浮点误差）")
    
    # 6. 打印模型信息
    print("\nONNX模型信息:")
    print(f"  输入: {[inp.name for inp in ort_session.get_inputs()]}")
    print(f"  输出: {[out.name for out in ort_session.get_outputs()]}")
    print(f"  输入形状: {[inp.shape for inp in ort_session.get_inputs()]}")
    print(f"  输出形状: {[out.shape for out in ort_session.get_outputs()]}")
    print(f"\n说明:")
    print(f"  - regressors: 包含2944个anchor的检测结果，每个anchor有18个值")
    print(f"    (4个bbox坐标 + 7个关键点的x,y坐标 = 4 + 14 = 18)")
    print(f"  - classificators: 包含2944个anchor的置信度分数")

if __name__ == "__main__":
    # 选择要导出的模型：
    
    # 1. 导出 BlazeFace front model (推荐，更轻量)
    # export_blazeface_to_onnx(back_model=False, output_path="blazeface_front.onnx")
    
    # 2. 导出 BlazeFace back model
    # export_blazeface_to_onnx(back_model=True, output_path="blazeface_back.onnx")
    
    # 3. 导出 BlazeHandLandmark 模型
    # export_blazehand_landmark_to_onnx()
    
    # 4. 导出 BlazePalm 模型 (新增)
    export_blazepalm_to_onnx()
    
    print("\n" + "="*60)
    print("提示：修改上面的代码来选择要导出的模型")
    print("="*60)