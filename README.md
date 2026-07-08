# LabelPrintAgent Backend

提供一个最简的 FastAPI 服务，用于与 DashScope 智能体交互并调用 `DataAccess/ZPLAgent.py` 中的方法。

## 环境准备

1. 使用虚拟环境（已在 `.venv` 配置）并安装依赖：

```powershell
& "C:\MyWork\Program\99-zpl\LabelPrintAgent\.venv\Scripts\python.exe" -m pip install -r requirements.txt
```

2. 配置密钥与代理（推荐使用配置文件）：

- 参考模板 [config.example.json](config.example.json)，在本地创建/编辑你的 [config.json](config.json) 并填入：

```json
{
  "DASHSCOPE_API_KEY": "你的APIKey",
  "DASHSCOPE_APP_ID_ReadPicture": "你的智能体应用ID",
  "USE_PROXY": false,
  "PROXY_URL": "",
  "NO_PROXY": "dashscope.aliyuncs.com"
}
```

- 可选：用环境变量作为兜底或覆盖（PowerShell）：

```powershell
$env:DASHSCOPE_API_KEY = "你的APIKey"
$env:DASHSCOPE_APP_ID_ReadPicture = "你的智能体应用ID"
# 如果你将配置文件放在别处，可以指定路径：
$env:ZPL_CONFIG = "C:\\path\\to\\your\\config.json"
```

提示：为避免意外清空你的密钥，我们今后不会自动修改 [config.json](config.json)。如需使用其他路径，请设置 `ZPL_CONFIG` 指向你的私有配置文件。

如果你遇到本地代理导致的连接错误（例如指向 127.0.0.1:3128），可以临时在当前会话禁用代理：

```powershell
Remove-Item Env:HTTP_PROXY -ErrorAction SilentlyContinue
Remove-Item Env:HTTPS_PROXY -ErrorAction SilentlyContinue
$env:NO_PROXY = "dashscope.aliyuncs.com"
```

## 运行

```powershell
& "C:\MyWork\Program\99-zpl\LabelPrintAgent\.venv\Scripts\python.exe" -m API.MainApi
```

## 服务器启动范式

请始终在项目根目录启动（目录中应能看到 `API/`、`Business/`、`Common/`）。

1. 进入项目目录并激活虚拟环境：

```powershell
Set-Location D:\WebApp\LabelAgent_Python\LabelAgent_Backend_20260601
& .\.venv\Scripts\Activate.ps1
```

2. 设置监听地址与端口（可按需修改）：

```powershell
$env:LABELAGENT_HOST = "0.0.0.0"
$env:LABELAGENT_PORT = "8000"
```

3. 推荐启动方式（模块方式，避免 `ModuleNotFoundError: No module named 'API'`）：

```powershell
python -m API.MainApi
```

4. 如需显式指定解释器：

```powershell
D:\WebApp\LabelAgent_Python\.venv\Scripts\python.exe -m API.MainApi
```

5. 兼容方式（直接运行脚本，当前版本已兼容）：

```powershell
D:\WebApp\LabelAgent_Python\.venv\Scripts\python.exe D:\WebApp\LabelAgent_Python\LabelAgent_Backend_20260601\API\MainApi.py
```

补充说明：

- 若命令行位于 `API/` 子目录再执行 `python MainApi.py`，更容易出现包导入路径问题。
- 若服务器用 Nginx/IIS 反向代理，请把上游转发到 `http://127.0.0.1:8000`。

启动后可访问：

- LabelAgent API 文档：`http://localhost:8000/label/docs`

## 说明

- 分层结构：
  - API：HTTP 路由与参数接收（`API/LabelAgentApi.py`）。
  - Business：业务编排与用例流（`Business/LabelAgent.py`）。
  - DataAccess：第三方服务访问（`DataAccess/ZPLAgent.py`、`DataAccess/BoschLLM.py`）。
  - Common：通用配置与 SSE 流格式化（`Common/config.py`、`Common/streaming.py`）。
  - Model：API 响应 DTO（`Model/api_models.py`）。

- `DataAccess/ZPLAgent.py` 暴露了 `call_agent(prompt: str, app_id: Optional[str] = None) -> Tuple[int, str]` 方法，返回 `(status_code, text)`。
- 优先读取 [config.json](config.json)；若配置缺失则读取环境变量。
- 如果缺少 `DASHSCOPE_API_KEY` 或 `app_id`，接口会返回错误信息。
