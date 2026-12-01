#!/usr/bin/env bash
set -euo pipefail

if [[ $# == 0 || "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    cat <<'HELP'
在服务器的项目根目录使用：
  bash run.sh init <场景路径>   保存数据集路径（首次或切换场景时）
  bash run.sh web               普通启动
  bash run.sh ssh               VS Code Remote SSH 启动，并请求转发/打开网页

web 与 ssh 二选一，保持启动终端运行；Ctrl+C 停止服务。
高级参数：bash run.sh web --help；辅助功能见 README 最下方。
HELP
    exit 0
fi

if [[ "$1" == "ssh" ]]; then
    shift
    set -- web --open-browser "$@"
fi

# Ask the connected VS Code client to tunnel/open the URL through its session.
# This does not start another SSH login, so password/MFA are not repeated here.
if [[ "${1:-}" == "open" ]]; then
    shift
    AXIS_OPEN_PORT=18080
    if [[ $# == 1 && ( "$1" == "--help" || "$1" == "-h" ) ]]; then
        echo "用法：bash run.sh open [--port PORT]"
        echo "在已登录的 VS Code Remote SSH 终端使用当前连接转发并请求打开网页；需先保持 web 服务运行。"
        exit 0
    fi
    if [[ $# == 2 && "$1" == "--port" ]]; then
        AXIS_OPEN_PORT=$2
    elif [[ $# != 0 ]]; then
        echo "错误：用法为 bash run.sh open [--port PORT]。" >&2
        exit 2
    fi
    if [[ ! "$AXIS_OPEN_PORT" =~ ^[0-9]{1,5}$ ]]; then
        echo "错误：端口需要为 1–65535 的整数。" >&2
        exit 2
    fi
    AXIS_OPEN_PORT=$((10#$AXIS_OPEN_PORT))
    if (( AXIS_OPEN_PORT < 1 || AXIS_OPEN_PORT > 65535 )); then
        echo "错误：端口需要为 1–65535 的整数。" >&2
        exit 2
    fi
    if [[ -z "${VSCODE_IPC_HOOK_CLI:-}" ]] || ! command -v code >/dev/null 2>&1; then
        echo "错误：请在已连接服务器的 VS Code Remote SSH 终端运行；也可在 Ports 面板手动转发端口 $AXIS_OPEN_PORT。" >&2
        exit 2
    fi
    echo "请求当前 VS Code 会话转发并打开网页；本地实际地址以 Ports 面板为准。"
    exec code --openExternal "http://127.0.0.1:$AXIS_OPEN_PORT"
fi

# Tunnel mode can run on the browser's computer with just this file and OpenSSH.
# Handle it before looking for Python or any project-local files.
if [[ "${1:-}" == "tunnel" ]]; then
    shift
    axis_tunnel_help() {
        cat <<'HELP'
用法：bash run.sh tunnel [user@]server [选项] [-- SSH选项...]
在浏览器所在电脑的本地终端运行；服务器另一个终端保持 bash run.sh web 运行。
此模式只需要 Bash 和 OpenSSH，不需要 Python、CUDA 或其他项目文件。
此模式会新建 SSH 连接，按提示输入密码 / authcode；VS Code 用户优先在 Ports 面板转发，复用已登录连接。

  --port PORT         服务器 web 端口，默认 18080
  --local-port PORT   本地浏览器端口，默认与服务器端口相同
  --ssh-port PORT     SSH 登录端口，默认沿用 SSH 配置
  --print             只打印 SSH 命令，不建立连接
  -h, --help          显示此帮助

示例：bash run.sh tunnel user@server
      bash run.sh tunnel my-server --port 18080 --local-port 18765 -- -J jump-host
HELP
    }
    axis_tunnel_error() { echo "错误：$*" >&2; exit 2; }
    AXIS_TUNNEL_TARGET=""
    AXIS_TUNNEL_PORT=18080
    AXIS_TUNNEL_LOCAL_PORT=""
    AXIS_TUNNEL_SSH_PORT=""
    AXIS_TUNNEL_PRINT=0
    while [[ $# -gt 0 ]]; do
        case "$1" in
            -h|--help) axis_tunnel_help; exit 0 ;;
            --print) AXIS_TUNNEL_PRINT=1; shift ;;
            --port|--local-port|--ssh-port)
                [[ $# -ge 2 ]] || axis_tunnel_error "$1 缺少端口。"
                [[ "$2" =~ ^[0-9]{1,5}$ ]] || axis_tunnel_error "端口需要为 1–65535 的整数。"
                AXIS_TUNNEL_VALUE=$((10#$2))
                (( AXIS_TUNNEL_VALUE >= 1 && AXIS_TUNNEL_VALUE <= 65535 )) || axis_tunnel_error "端口需要为 1–65535 的整数。"
                case "$1" in
                    --port) AXIS_TUNNEL_PORT=$AXIS_TUNNEL_VALUE ;;
                    --local-port) AXIS_TUNNEL_LOCAL_PORT=$AXIS_TUNNEL_VALUE ;;
                    --ssh-port) AXIS_TUNNEL_SSH_PORT=$AXIS_TUNNEL_VALUE ;;
                esac
                shift 2 ;;
            --) shift; break ;;
            -*) axis_tunnel_error "未知选项 $1；使用 tunnel --help 查看用法。" ;;
            *)
                [[ -z "$AXIS_TUNNEL_TARGET" ]] || axis_tunnel_error "只接受一个 SSH 目标；额外 SSH 参数请放在 -- 后。"
                AXIS_TUNNEL_TARGET=$1
                shift ;;
        esac
    done
    [[ -n "$AXIS_TUNNEL_TARGET" ]] || axis_tunnel_error "请指定 SSH 目标，例如 bash run.sh tunnel user@server。"
    AXIS_TUNNEL_LOCAL_PORT=${AXIS_TUNNEL_LOCAL_PORT:-$AXIS_TUNNEL_PORT}
    AXIS_TUNNEL_COMMAND=(ssh -N -T -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3)
    if [[ -n "$AXIS_TUNNEL_SSH_PORT" ]]; then
        AXIS_TUNNEL_COMMAND+=(-p "$AXIS_TUNNEL_SSH_PORT")
    fi
    AXIS_TUNNEL_COMMAND+=(-L "127.0.0.1:$AXIS_TUNNEL_LOCAL_PORT:127.0.0.1:$AXIS_TUNNEL_PORT")
    AXIS_TUNNEL_COMMAND+=("$@" "$AXIS_TUNNEL_TARGET")
    if [[ "$AXIS_TUNNEL_PRINT" == 1 ]]; then
        printf '%q ' "${AXIS_TUNNEL_COMMAND[@]}"
        printf '\n'
        exit 0
    fi
    if [[ -n "${SSH_CONNECTION:-}${SSH_TTY:-}" ]]; then
        axis_tunnel_error "当前是 SSH 服务器终端。请在浏览器所在电脑的本地终端运行转发命令；可加 --print 仅查看命令。"
    fi
    command -v ssh >/dev/null 2>&1 || axis_tunnel_error "找不到 OpenSSH 客户端 ssh。"
    echo "正在建立隧道：本地 $AXIS_TUNNEL_LOCAL_PORT → 服务器 $AXIS_TUNNEL_PORT。"
    echo "此模式新建 SSH 连接；请按提示输入密码 / authcode。VS Code 已登录时，可直接用 Ports 面板转发。"
    echo "连接建立后，在本机浏览器打开 http://127.0.0.1:$AXIS_TUNNEL_LOCAL_PORT；保持此终端运行，Ctrl+C 停止转发。"
    echo "服务器上的 bash run.sh web 也需要保持运行；SSH 连接失败或本地端口被占用时会退出并报错。"
    exec "${AXIS_TUNNEL_COMMAND[@]}"
fi

AXIS_TOOL_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$AXIS_TOOL_ROOT"

if [[ -n "${AXIS_TOOL_PYTHON:-}" ]]; then
    exec "$AXIS_TOOL_PYTHON" "$AXIS_TOOL_ROOT/axis_tool.py" "$@"
fi

# The initializer records the chosen interpreter in an ignored local config.
# No environments are modified and no packages are installed by this launcher.
AXIS_TOOL_BOOTSTRAP=""
for AXIS_TOOL_CANDIDATE in "$AXIS_TOOL_ROOT/.venv/bin/python" python3 python; do
    if command -v "$AXIS_TOOL_CANDIDATE" >/dev/null 2>&1; then
        AXIS_TOOL_BOOTSTRAP="$AXIS_TOOL_CANDIDATE"
        break
    fi
done
if [[ -z "$AXIS_TOOL_BOOTSTRAP" ]]; then
    echo "找不到 Python；请安装 Python 3.7+，或设置 AXIS_TOOL_PYTHON。" >&2
    exit 2
fi
if [[ -f "$AXIS_TOOL_ROOT/axis-tool.local.json" ]]; then
    AXIS_TOOL_CONFIG_PYTHON="$("$AXIS_TOOL_BOOTSTRAP" - "$AXIS_TOOL_ROOT/axis-tool.local.json" <<'PY'
import json
import sys
try:
    with open(sys.argv[1], encoding="utf-8") as source:
        config = json.load(source)
    if not isinstance(config, dict):
        raise ValueError("需要 JSON 对象")
    executable = config.get("python")
    if executable is not None and (not isinstance(executable, str) or not executable.strip()):
        raise ValueError("python 需要非空解释器路径或 null")
    print(executable or "")
except (OSError, ValueError) as error:
    sys.exit("本地配置读取失败: %s；可用 AXIS_TOOL_PYTHON 指定解释器后修正配置。" % error)
PY
)"
    if [[ -n "$AXIS_TOOL_CONFIG_PYTHON" ]]; then
        if ! command -v "$AXIS_TOOL_CONFIG_PYTHON" >/dev/null 2>&1; then
            echo "本地配置的 Python 不可执行；请用 AXIS_TOOL_PYTHON 覆盖后重新运行 init。" >&2
            exit 2
        fi
        exec "$AXIS_TOOL_CONFIG_PYTHON" "$AXIS_TOOL_ROOT/axis_tool.py" "$@"
    fi
fi
exec "$AXIS_TOOL_BOOTSTRAP" "$AXIS_TOOL_ROOT/axis_tool.py" "$@"
