# TH07 同一原作回放方式的 AI 训练画面

七局均来自原版 TH07 1.00b 的 Normal 灵梦 A、冻结父策略和已通过原生按键核验的 TRAIN 录像。共取得 10,430 张回放画面，9,765 个样本同时具有连续五张画面、原始按键和同刻可核对的分数与库存。

| 原种子 | 回放主机 | 原生帧范围 | 取得画面 | 可用样本 | 原生帧/秒 |
|---:|---|---:|---:|---:|---:|
| 21771251 | Accelerator | 4–7072 | 1,687 | 1,601 | 62.89 |
| 21771252 | Accelerator | 4–7132 | 1,712 | 1,626 | 62.40 |
| 21771253 | Endeavor | 4–4760 | 1,184 | 1,133 | 48.48 |
| 21771351 | Endeavor | 4–5028 | 1,250 | 1,178 | 44.93 |
| 21771352 | Accelerator | 4–6356 | 1,504 | 1,415 | 63.42 |
| 21771353 | Endeavor | 4–8668 | 2,062 | 1,867 | 47.49 |
| 21771354 | Accelerator | 4–4184 | 1,031 | 945 | 59.95 |

每张画面均核验了回放游标、当前键和上一键。10,417/10,430 张画面还在相同原生时刻与游戏实况的分数和资源相符；最终 9,765 个样本的随后四个键也逐一匹配原局可操作时段。官方回放在最终记录后多存三个键槽，末尾跨出原局的窗口已剔除。

两种观察都用人类数据采集器相同的原作时钟、画面区域和缩小规则；39 张稀疏全彩画面的独立逐像素换算全部通过。同一原局时刻的实况与回放画面另做比较，共 9,765 对，其中 2 对逐字节相同，0–255 灰度上的平均绝对差为 0.502。这些差异包含采图与渲染各自的时间差。

训练代码从 [qualified-train.json](qualified-train.json) 读取文件及 SHA-256。相邻样本必须在原生时间上恰好相差四帧。首次启动的兼容性检查发现两台机器的系统库不支持十进制参数解析所用的符号；原作启动前已替换解析函数和验证二进制。每个登记来源实际只回放一次。

## 公开原始数据

七份 ZIP 均可直接解压到同一目录，目录名与训练清单的 `native_path` 一致。每份均有回放画面、原局的模型画面、动作与库存日志、原生录键和校验图。原作程序和官方回放容器由原持有人保管；来源 SHA-256 记录在协议中。

| 原种子 | 字节数 | ZIP SHA-256 |
|---:|---:|---|
| [21771251](https://github.com/Moonbow1969/touhou-training/releases/download/th07-ai-human-replay-domain/th07-ai-same-human-render-train-21771251.zip) | 28,466,989 | `164eedb02c7a5a2d0afe94f62c5444782d19626ea4bb1b9c419276482c50bf30` |
| [21771252](https://github.com/Moonbow1969/touhou-training/releases/download/th07-ai-human-replay-domain/th07-ai-same-human-render-train-21771252.zip) | 28,567,175 | `fcab417599f52390287b5b5ef933588a3a3342004185540ed2b490c927add253` |
| [21771253](https://github.com/Moonbow1969/touhou-training/releases/download/th07-ai-human-replay-domain/th07-ai-same-human-render-train-21771253.zip) | 19,274,085 | `86a399892c20c6a8960550bed3d960df8969f50f4c100f170ec3dd62339da810` |
| [21771351](https://github.com/Moonbow1969/touhou-training/releases/download/th07-ai-human-replay-domain/th07-ai-same-human-render-train-21771351.zip) | 20,869,584 | `7fff1fd71294aa635cde9da1c30a372e81183d58a3b8bb8ba6953cdfcd1b4a54` |
| [21771352](https://github.com/Moonbow1969/touhou-training/releases/download/th07-ai-human-replay-domain/th07-ai-same-human-render-train-21771352.zip) | 24,954,249 | `f6a71679165b7d653e19f593e62fc80ec1646ccb19515f76db9d8dffe1bd6fce` |
| [21771353](https://github.com/Moonbow1969/touhou-training/releases/download/th07-ai-human-replay-domain/th07-ai-same-human-render-train-21771353.zip) | 35,318,098 | `c1104687f85ce0c8602df0773f06220699bdcf6fcb7d08ca99999707e8a7c5c1` |
| [21771354](https://github.com/Moonbow1969/touhou-training/releases/download/th07-ai-human-replay-domain/th07-ai-same-human-render-train-21771354.zip) | 17,784,066 | `e368ec8ff5d130769ee4853dbe4d9aafc737b8ec60a769c8a93887fc242288d5` |

包含文件的 SHA-256 见 [公开证据索引](public-archive-index.json)。独立复算器读取每份 ZIP，验证原生时钟、相邻画面、色彩转换、原生按键、库存、标签与原局画面差异。[逐局复算结果](public-verification.json) · [采集与验证源码](../../../tools/rollout-worker-probe/th07-retail100b/ai-replay-domain)

从仓库根目录执行，最后一个路径指向下载的七份 ZIP。

```sh
python tools/rollout-worker-probe/th07-retail100b/ai-replay-domain/public_verify.py results/2026-11-26-original-camera-training/th07-ai-human-replay-domain /path/to/zips
```
