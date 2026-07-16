#!/usr/bin/env python3

"""使用模拟观测值无限循环运行 policy.pt 推理。"""

import time
from pathlib import Path

import torch


# policy.pt 与当前脚本放在同一目录。
POLICY_PATH = Path(__file__).resolve().with_name("policy.pt")

# 训练环境控制频率为 50 Hz：1 / 50 = 0.02 秒。
CONTROL_PERIOD = 0.02


def get_mock_observation(last_action: torch.Tensor) -> torch.Tensor:
    """生成一帧 28 维模拟观测；以后在这里替换为串口接收数据。"""
    observation = [
        # 0～2：机体坐标系下的底盘线速度 x、y、z（m/s）。
        0.0,
        0.0,
        0.0,
        # 3～5：机体坐标系下的底盘角速度 x、y、z（rad/s）。
        0.0,
        0.0,
        0.0,
        # 6～8：重力方向在机体坐标系下的投影；水平静止时约为 [0, 0, -1]。
        0.0,
        0.0,
        -1.0,
        # 9～11：目标线速度 x、目标线速度 y、目标 yaw 角速度。
        0.0,
        0.0,
        0.0,
        # 12～15：左前、左后、右前、右后腿关节相对位置（rad）。
        0.0,
        0.0,
        0.0,
        0.0,
        # 16～21：左前、左后、左轮、右前、右后、右轮关节速度（rad/s）。
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        # 22～27：上一控制周期的 6 维原始策略输出，在下面自动写入。
        *last_action.tolist(),
    ]
    return torch.tensor(observation, dtype=torch.float32)


def main() -> None:
    """加载策略并以 50 Hz 无限循环执行推理。"""
    torch.set_num_threads(1)

    policy = torch.jit.load(str(POLICY_PATH), map_location="cpu")
    policy.eval()

    # 刚启动时没有上一周期动作，因此初始化为 6 个零。
    last_action = torch.zeros(6, dtype=torch.float32)

    print(f"已加载模型：{POLICY_PATH}")
    print("开始无限循环推理，按 Ctrl+C 停止。")

    try:
        while True:
            start_time = time.perf_counter()

            # 当前为模拟输入；接入单片机后，将此函数替换为串口读取和数据解析。
            observation = get_mock_observation(last_action)

            # 模型输入形状必须是 [batch_size, 28]，因此增加一个 batch 维度。
            with torch.inference_mode():
                action = policy(observation.unsqueeze(0)).squeeze(0)

            print(f"observation={observation.tolist()}")
            print(f"action={action.tolist()}")

            # 保存原始策略输出，作为下一周期观测的最后 6 维。
            last_action.copy_(action)

            # 保持约 50 Hz；推理和打印耗时过长时不再额外等待。
            remaining_time = CONTROL_PERIOD - (time.perf_counter() - start_time)
            if remaining_time > 0.0:
                time.sleep(remaining_time)
    except KeyboardInterrupt:
        print("\n推理已停止。")


if __name__ == "__main__":
    main()