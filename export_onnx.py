import torch
import torch.onnx
import numpy as np
from blazeface import BlazeFace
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

def export_both_models():
    """导出front和back两个模型"""
    
    print("导出两个BlazeFace模型到ONNX...")
    
    # 导出front model (128x128)
    front_path = export_blazeface_to_onnx(back_model=False, output_path="blazeface_front.onnx")
    
    print("\n" + "="*50 + "\n")
    
    # 导出back model (256x256)  
    back_path = export_blazeface_to_onnx(back_model=True, output_path="blazeface_back.onnx")
    
    print(f"\n=== 导出完成 ===")
    print(f"Front Model: {front_path}")
    print(f"Back Model: {back_path}")

if __name__ == "__main__":
    # 导出front model (推荐，更轻量)
    export_blazeface_to_onnx(back_model=False)
    
    # 如果需要导出back model，取消下面的注释
    # export_blazeface_to_onnx(back_model=True)
    
    # 或者导出两个模型
    # export_both_models()