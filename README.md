# Umeko RubikSQL

Umeko 的 Cowork 数据角色通过 MCP 标准输入输出调用 RubikSQL。用户添加 Excel 或 CSV 后，引擎把表格导入本地 SQLite，建立知识索引，用中文问题检索相关内容并执行查询。桥接程序提供 `add_data_file`、`data_status`、`list_data` 和 `ask`。

## 安装与运行

Umeko 从内置目录读取 [GitHub Releases](https://github.com/umekolab/umeko-rubiksql/releases) 地址、大小和 SHA-256，分别下载引擎和中文嵌入模型。离线用户可在 Umeko 中导入同一对 ZIP。引擎包解压后保留整个 `rubik/` 目录，入口是 `rubik/rubik.exe`。权重包解压后包含 `bge-base-zh-v1.5/model.onnx` 和 `bge-base-zh-v1.5/tokenizer.json`。引擎升级时可复用同一版模型。

Umeko 启动进程时传入以下环境变量。

|变量|用途|
|---|---|
|`RUBIK_HOME`|当前用户可写的状态和数据目录|
|`RUBIK_WEIGHTS`|包含两个模型文件的 `bge-base-zh-v1.5` 目录绝对路径|
|`RUBIK_EMBED_MODEL`|本地嵌入模型名 `bge-base-zh-v1.5`|
|`RUBIK_CHAT_URL`|兼容 OpenAI 的聊天服务基础地址，含 `/v1`|
|`RUBIK_CHAT_KEY`|聊天服务访问密钥，由宿主进程传入，只保存在内存中，不写入磁盘|
|`RUBIK_CHAT_MODEL`|聊天服务使用的模型名|
|`RUBIK_EXPORT_DIR`|可选。本对话导出 CSV 的目录；未设置或不可写时使用 `RUBIK_HOME/exports`|
|`RUBIK_HB_HOME`|可选。HeavenBase 数据目录的根，后台进程在其下使用 `v1` 子目录；未设置或为空时使用 `RUBIK_HOME\h`。多个 RUBIK_HOME 可以共用同一个目录|

### 后台服务与会话

独立模式由首次工具调用启动后台服务，默认空闲 10 分钟后退出。宿主管理模式由宿主在共享的 Windows 作业对象中运行 `rubik.exe daemon --host-managed <RUBIK_HOME>`，通过标准输入发送一行包含 `admin_token` 的 UTF-8 JSON。宿主以管理员 Bearer 令牌调用 `POST /admin/sessions` 注册 `session_id`、`token` 和可选的绝对路径 `export_dir`。每个标准输入输出客户端设置 `RUBIK_SHARED_MODE=1` 和自己的 `RUBIK_SESSION_TOKEN`。服务在内存中保存令牌和聊天密钥，为每个会话分配独立项目，通过本机中继并发访问各自的模型。注册路径匹配时导出到指定目录，其余情况导出到 `RUBIK_HOME/exports/<session_id>`。

宿主用 `DELETE /admin/sessions/{id}/token` 撤销授权，用 `DELETE /admin/sessions/{id}` 删除会话数据，用 `POST /retire` 关闭服务。宿主管理模式默认保持服务运行。嵌入进程按需启动，默认空闲 180 秒后退出。知识工作区缓存默认容量为 4，空闲期限为 300 秒。客户端应根据 MCP 进度通知延长请求超时。`data_status` 的结构化输出见 `apps/umeko-bridge/contract.py`。

在 Windows 上，本程序对路径长度设有固定上限，与系统是否开启长路径支持无关。上限按解析后的绝对路径的 UTF-16 编码单元数计算：`RUBIK_HOME` 最长 104，`RUBIK_HB_HOME` 最长 94，`RUBIK_WEIGHTS` 最长 244，`RUBIK_EXPORT_DIR` 最长 200；未设置 `RUBIK_HB_HOME` 或其为空时，`RUBIK_HOME` 最长 92。超出时第一次调用工具就返回启动失败，不创建任何文件；导出目录超长时改用 `RUBIK_HOME/exports`。路径包含中文等非 ASCII 字符时，需要 Windows 10 1903 或更新版本。后台服务、引擎和嵌入进程不读写用户个人目录下的 `.heavenbase`。HeavenBase 会把 `RUBIK_HB_HOME` 下模块快照的文件和文件夹设为只读；删除该目录或 `RUBIK_HOME` 前，先结束使用它的后台服务，再清除文件和文件夹的只读属性。

## 构建

在 Windows x64 上，从仓库根目录用全新的 Python 3.11.9 虚拟环境执行下列命令。脚本按提交时间生成 UTC 构建标记，在暂存目录用 PyInstaller 6.22.2 打包。仅在构建新版权重时添加 `--weights`。下例通过 GitHub CLI 读取已发布权重的元数据。

```powershell
python -m pip install --no-deps --ignore-installed --report tools.json -r requirements-build.txt
python -m pip install --no-deps --no-build-isolation --report runtime.json -r requirements-windows.txt
python packaging/bundle.py 0.1.0
```

输出在 `release/`。发布时用 GitHub Actions 的 Package Windows 工作流指定新版本。引擎发布页包含 `manifest.json`，模型使用独立标签 `weights-bge-base-zh-v1.5-r1`。

## 许可

本项目采用 [MIT 许可证](LICENSE)。引擎发布页提供 `inventory.json`，列出引擎和权重包含的第三方组件。

## 致谢

[RubikSQL](https://github.com/RubikSQL/RubikSQL) 与[论文](https://arxiv.org/abs/2508.17590)提供自然语言查询和知识库方法。引擎使用 Magolor 的 [HeavenBase](https://pypi.org/project/heavenbase/) 随仓库分发的 wheel。本地中文嵌入采用 [BAAI bge-base-zh-v1.5](https://huggingface.co/BAAI/bge-base-zh-v1.5) 的 [Xenova ONNX 导出](https://huggingface.co/Xenova/bge-base-zh-v1.5)。

---

## English

Umeko's Cowork data role talks to RubikSQL over MCP stdio. The engine imports Excel and CSV files into local SQLite, indexes the tables, retrieves context for a question and runs SQL. The bridge exposes `add_data_file`, `data_status`, `list_data` and `ask`.

### Installation and configuration

Umeko uses its built-in catalog to download the engine and embedding model from [GitHub Releases](https://github.com/umekolab/umeko-rubiksql/releases) and check their sizes and SHA-256 digests. Offline import uses the same two ZIP files. Keep the whole `rubik/` folder and start `rubik/rubik.exe`. The model archive contains `bge-base-zh-v1.5/model.onnx` and `bge-base-zh-v1.5/tokenizer.json`. Engine upgrades reuse the installed model version.

|Variable|Value supplied by Umeko|
|---|---|
|`RUBIK_HOME`|Writable per-user data and state directory|
|`RUBIK_WEIGHTS`|Absolute path to the `bge-base-zh-v1.5` folder containing both files|
|`RUBIK_EMBED_MODEL`|Local embedding model name, `bge-base-zh-v1.5`|
|`RUBIK_CHAT_URL`|OpenAI-compatible chat base URL including `/v1`|
|`RUBIK_CHAT_KEY`|Chat service key passed through the process environment; kept in memory only, never written to disk|
|`RUBIK_CHAT_MODEL`|Chat model name|
|`RUBIK_EXPORT_DIR`|Optional. Folder for this conversation's CSV exports; `RUBIK_HOME/exports` when unset or not writable|
|`RUBIK_HB_HOME`|Optional. Root of the HeavenBase data folder; the background processes use its `v1` subfolder. `RUBIK_HOME\h` when unset or empty. Several RUBIK_HOME folders can share one|

### Service lifetime and sessions

Standalone clients start the service on first use. The default idle timeout is ten minutes. In host-managed mode, start `rubik.exe daemon --host-managed <RUBIK_HOME>` in a shared Windows job object and send one UTF-8 JSON line containing `admin_token` on stdin. Use the admin bearer token to register a `session_id`, a `token` and an optional absolute `export_dir` with `POST /admin/sessions`. Set `RUBIK_SHARED_MODE=1` and the corresponding `RUBIK_SESSION_TOKEN` for each stdio client. Each session has its own project and chat model. The loopback relay keeps chat keys in memory. Exports use the matching registered directory or fall back to `RUBIK_HOME/exports/<session_id>`.

Use `DELETE /admin/sessions/{id}/token` to revoke access, `DELETE /admin/sessions/{id}` to erase session data and `POST /retire` to stop the service. By default the host keeps the service alive. The embedding process starts on demand and exits after 180 idle seconds. The workspace cache defaults to four entries and a 300-second idle timeout. Extend request timeouts on MCP progress notifications. See `apps/umeko-bridge/contract.py` for structured data_status output.

On Windows, the program enforces fixed path length limits whether or not long path support is enabled. They count UTF-16 code units of the resolved absolute path: `RUBIK_HOME` at most 104, `RUBIK_HB_HOME` 94, `RUBIK_WEIGHTS` 244 and `RUBIK_EXPORT_DIR` 200; when `RUBIK_HB_HOME` is unset or empty, `RUBIK_HOME` at most 92. A longer path makes the first tool call return a start failure without creating any file; a longer export folder falls back to `RUBIK_HOME/exports`. Paths with non-ASCII characters, such as Chinese, need Windows 10 version 1903 or later. The background service, the engine and the embedding process never read or write `.heavenbase` in the user's profile. HeavenBase marks the files and folders of its module snapshot under `RUBIK_HB_HOME` read-only; before deleting that folder or `RUBIK_HOME`, end the background service that uses it, then clear the read-only attribute on its files and folders.

### Building

Run the PowerShell commands above from the repository root in a fresh Python 3.11.9 virtual environment on Windows x64. PyInstaller 6.22.2 freezes a staging copy with the commit time in UTC. Use `--weights` only when building a new weights release. The example reads the published weights metadata with GitHub CLI. Find the output in `release/`. Use the Package Windows workflow with a fresh version for each release. The engine release carries `manifest.json`. The weights use their own tag, `weights-bge-base-zh-v1.5-r1`.

### License

This project uses the [MIT License](LICENSE). Each engine release includes `inventory.json` with the third-party components in both archives.

### Credits

[RubikSQL](https://github.com/RubikSQL/RubikSQL) and its [paper](https://arxiv.org/abs/2508.17590) describe the knowledge-based SQL approach. The engine uses the vendored wheel of [HeavenBase](https://pypi.org/project/heavenbase/) by Magolor. Local embeddings use [BAAI bge-base-zh-v1.5](https://huggingface.co/BAAI/bge-base-zh-v1.5) exported to [ONNX by Xenova](https://huggingface.co/Xenova/bge-base-zh-v1.5).
