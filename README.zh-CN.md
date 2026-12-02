<div align="center">

<img src="app/app-icon.png" width="160" alt="VoxWeaver" />

# voxwaver

基于 [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) 与
[Higgs TTS 3](https://huggingface.co/NeemaShioSe/HiggsTTS3.gguf) 的本地离线文本转语音（TTS）桌面应用

安装即可直接使用 · 完全离线 · macOS Metal / NVIDIA CUDA 加速

[English](README.md) | **简体中文**

</div>

## 界面截图

**工作台**：输入文本、选择声音，一键生成语音

![工作台](example/workspace.jpg)

**声音库**：零样本克隆声音，卡片可直接试听

![声音库](example/voices.jpg)

## 安装

从 [GitHub Releases](https://github.com/adamswanglin/voxwaver/releases) 下载对应平台的安装包，安装后即可直接使用：

| 平台 | 安装包 | 推理加速 |
| --- | --- | --- |
| macOS | `.dmg` | Metal |
| Windows | `.exe` 安装器 | CUDA（无 NVIDIA 显卡时自动回退 CPU） |
| Linux | `.AppImage` / `.deb` | CUDA（无 NVIDIA 显卡时自动回退 CPU） |

**macOS：应用未签名**（没有 Apple 开发者账号），首次直接打开会提示"已损坏"。
安装后先执行一次以下命令清除隔离属性（之后每装一个新版本同样需要），即可正常打开：

```sh
xattr -cr /Applications/VoxWeaver.app
```

## 快速上手

1. 安装并打开应用，无需配置任何环境；
2. 首次使用在「设置 → 模型」一键下载一个模型（仅需一次）：
   **OmniVoice**（约 3.3 GB）或 **Higgs TTS 3** 的 GGUF 量化版
   （Q4_K 2.8 GB / Q6_K 4.0 GB / Q8_0 5.1 GB），对比见下文[「模型」](#模型)。
   也可自己下载文件后关联：
   - **OmniVoice**：从 [k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice)
     下载（git clone 需安装 [Git LFS](https://git-lfs.com)，否则音频
     tokenizer 权重是残缺的指针文件），然后在「设置 → 模型 → 选择本地
     模型文件夹」关联；文件夹须包含 `model.safetensors`、`tokenizer.json`
     和 `audio_tokenizer/model.safetensors`。
   - **Higgs TTS 3**：从
     [NeemaShioSe/HiggsTTS3.gguf](https://huggingface.co/NeemaShioSe/HiggsTTS3.gguf)
     下载 `higgs_tts_v3_tokenizer.json` 和所选档位的 `.gguf`
     （`higgs-v3-tts-q4_k.gguf`、`higgs-v3-tts-q6_k.gguf` 或
     `higgs-v3-tts-q8_0.gguf`）放进同一个文件夹，同样方式关联。
3. 在「工作台」输入文本、选择声音，点击生成；同一种子结果完全可复现。
   已安装的模型可随时在「设置 → 模型」之间切换，参数面板随当前模型变化；
4. 想复刻某个人的声音？在「声音库」按向导上传一段 WAV 样本，
   即可零样本（zero-shot）克隆。声音在两个模型下都能直接使用。

全部推理在本机完成，断网可用。数据（设置 / 声音 / 历史 / 音频 / 下载的模型）
保存在系统应用数据目录：`~/Library/Application Support/com.voxwaver.app/`（macOS）。

## 模型

VoxWeaver 内置两个引擎。两者都完全离线运行、输出 24 kHz 单声道音频、
能用一小段参考音频克隆音色、同种子可精确复现同一次生成；区别在于可调节的
内容与权重的许可。

| | OmniVoice | Higgs TTS 3 |
| --- | --- | --- |
| 权重文件 | `model.safetensors` + `audio_tokenizer/model.safetensors`，约 3.3 GB | GGUF 量化版：Q4_K 2.8 GB · Q6_K 4.0 GB · Q8_0 5.1 GB（越大越接近全精度模型） |
| 下载 | [k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) | [NeemaShioSe/HiggsTTS3.gguf](https://huggingface.co/NeemaShioSe/HiggsTTS3.gguf)——三个档位共用一个仓库和 tokenizer |
| 声音 | zero-shot 克隆 + 风格指令（说话人属性） | zero-shot 克隆——仅由参考音频决定音色 |
| 参数 | 14 个控件（语速、去掩码步数、引导强度、温度、分块等） | temperature 0.8 · top-k 50 · max tokens 1024 · seed 0（官方默认） |
| 输出语言标签 | 可选（默认跟随文本） | 不支持 |
| 许可 | CC-BY-NC | 仅限研究 / 非商用（`boson-higgs-tts3-research-and-non-commercial-license`） |

Higgs TTS 3 是因果模型（Qwen3-4B 主干 + RVQ 音频编解码器），逐音频帧生成，
在语句结束时自行停止。参考音频会按引擎各编码一次成 token 缓存
（Higgs TTS 3 的三个档位共用一份），因此为 OmniVoice 创建的声音在 Higgs TTS 3
下原样可用（反之亦然）；参数取值按模型分别记忆。

## 功能

- **工作台**：文本编辑（字数 / 时长估计、导入 .txt）、声音选择、
  风格指令（仅 OmniVoice）、按模型的采样参数（温度 / 种子，同种子完全可复现）、
  生成进度与中途取消
- **声音库**：zero-shot 克隆向导（定义人物 → 上传 WAV 样本 → 转写确认与编码），
  参考音频按引擎各编码一次为 token 缓存后复用，生成时不再重复编码，
  每个声音在两个模型下都可用；卡片可直接试听
- **历史记录**：本地持久化（JSON 元数据 + wav），批量导出 MP3 / 删除 /
  在文件夹中显示
- **播放器**：真实波形播放条，seek / 快进快退
- **设置**：设备（auto/CPU/Metal/CUDA）切换、模型管理
  （OmniVoice 与 Higgs TTS 3 各档位：HuggingFace 下载、导入本地目录、
  删除副本）、界面语言（13 种，同时作为合成语言标签）

## 技术文档

构建方法、推理链路与代码结构见 [TECHNICAL.md](TECHNICAL.md)（英文）。

## 许可

本仓库代码以 [Apache-2.0](LICENSE) 发布；模型权重遵循其原始许可：
OmniVoice 为 CC-BY-NC（受训练数据如 Emilia 的约束），详见
[k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice)；Higgs TTS 3
仅限研究与非商业用途（`boson-higgs-tts3-research-and-non-commercial-license`），
详见 [NeemaShioSe/HiggsTTS3.gguf](https://huggingface.co/NeemaShioSe/HiggsTTS3.gguf)。
