#!/bin/bash
# =============================================================================
# Script: start_jupyter.sh
# Objetivo: Aloca uma máquina no SLURM, inicia o Jupyter Lab no ambiente 'wgan',
#           estabelece o redirecionamento local e entrega o link pronto.
# =============================================================================

# Configurações padrão
PARTITION="${1:-cpu}"          # Pode passar 'gpu' ou 'cpu'
TIME_LIMIT="${2:-04:00:00}"     # Tempo de alocação (padrão: 4 horas)
PROJECT_DIR="$HOME/Desktop/WGAN"
JUPYTER_BIN="$HOME/miniconda3/envs/wgan/bin/jupyter"
PY="$HOME/miniconda3/envs/wgan/bin/python"

mkdir -p "$PROJECT_DIR/outputs/slurm"

echo "======================================================================"
echo "⚡ Alocando máquina no cluster SLURM (Partição: $PARTITION, Tempo: $TIME_LIMIT)..."
echo "======================================================================"

# Encontra a primeira porta livre a partir de uma porta base (padrão: 8888)
get_free_port() {
    local start_port="${1:-8888}"
    "$PY" -c "
import socket
port = $start_port
while True:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(('127.0.0.1', port))
        s.close()
        print(port)
        break
    except OSError:
        port += 1
"
}

LOGIN_PORT=$(get_free_port 8888)
NODE_PORT=$(get_free_port 18888)

if [ -z "$LOGIN_PORT" ] || [ -z "$NODE_PORT" ]; then
    echo "❌ Não foi possível determinar portas livres (verifique o Python em $PY)."
    exit 1
fi

JOB_NAME="jupyter_${USER}"
LOG_FILE="$PROJECT_DIR/outputs/slurm/jupyter_${PARTITION}_$$.log"
rm -f "$LOG_FILE"

PROXY_PID=""
SLURM_JOB_ID=""

cleanup() {
    echo ""
    echo "🛑 Encerrando sessão do Jupyter e liberando recursos..."
    if [ -n "$PROXY_PID" ]; then
        kill "$PROXY_PID" 2>/dev/null || true
    fi
    if [ -n "$SLURM_JOB_ID" ]; then
        scancel "$SLURM_JOB_ID" 2>/dev/null || true
    fi
    rm -f "$LOG_FILE"
    echo "✅ Recursos liberados com sucesso!"
    exit 0
}
trap cleanup SIGINT SIGTERM EXIT

# Cria script temporário de submissão do SLURM
SBATCH_SCRIPT="/tmp/run_jup_$$.sh"
cat << EOF > "$SBATCH_SCRIPT"
#!/bin/bash
#SBATCH --job-name=$JOB_NAME
#SBATCH --partition=$PARTITION
#SBATCH --time=$TIME_LIMIT
#SBATCH --output=$LOG_FILE
#SBATCH --error=$LOG_FILE

cd $PROJECT_DIR
exec $JUPYTER_BIN lab --no-browser --ip=0.0.0.0 --port=$NODE_PORT
EOF

echo "⏳ Submetendo requisição ao SLURM..."
JOB_OUTPUT=$(sbatch "$SBATCH_SCRIPT" 2>&1)
SBATCH_STATUS=$?
rm -f "$SBATCH_SCRIPT"

if [ $SBATCH_STATUS -ne 0 ]; then
    echo "❌ Erro ao submeter job no SLURM:"
    echo "$JOB_OUTPUT"
    exit 1
fi

SLURM_JOB_ID=$(echo "$JOB_OUTPUT" | awk '{print $NF}')
echo "📌 Job alocado no SLURM (ID: $SLURM_JOB_ID). Aguardando máquina ficar pronta..."

# Aguarda até o job começar a rodar e identificar o nó alocado
COMPUTE_NODE=""
while [ -z "$COMPUTE_NODE" ]; do
    COMPUTE_NODE=$(squeue -j "$SLURM_JOB_ID" -h -o "%N" 2>/dev/null | grep -v "ReqNodeNotAvail" | grep -v "^$" || true)
    JOB_STATE=$(squeue -j "$SLURM_JOB_ID" -h -o "%T" 2>/dev/null || true)
    
    if [ -z "$JOB_STATE" ] && [ -z "$COMPUTE_NODE" ]; then
        echo "❌ O job foi encerrado inesperadamente. Verifique a saída:"
        cat "$LOG_FILE" 2>/dev/null || true
        exit 1
    fi
    sleep 1
done

echo "🟢 Máquina alocada: $COMPUTE_NODE"
echo "⏳ Inicializando Jupyter Lab..."

# Aguarda o token aparecer no arquivo de log compartilhado
TOKEN_URL=""
TIMEOUT=60
COUNT=0
while [ -z "$TOKEN_URL" ]; do
    if [ -f "$LOG_FILE" ]; then
        TOKEN_URL=$(grep -m 1 -E "http://.*:[0-9]+/lab\?token=" "$LOG_FILE" 2>/dev/null || true)
        if [ -z "$TOKEN_URL" ]; then
            TOKEN_URL=$(grep -m 1 -E "http://.*:[0-9]+/\?token=" "$LOG_FILE" 2>/dev/null || true)
        fi
    fi
    sleep 1
    COUNT=$((COUNT + 1))
    if [ $COUNT -ge $TIMEOUT ]; then
        echo "❌ Tempo limite excedido aguardando o Jupyter inicializar."
        cat "$LOG_FILE" 2>/dev/null || true
        exit 1
    fi
done

# Extrai o token gerado pelo Jupyter
TOKEN=$(echo "$TOKEN_URL" | sed -n 's/.*token=\([a-zA-Z0-9_-]*\).*/\1/p')

# Inicia um proxy TCP transparente em Python em background
"$PY" -c "
import socket, threading, sys

def pipe(src, dst):
    try:
        while True:
            data = src.recv(4096)
            if not data: break
            dst.sendall(data)
    except: pass
    finally:
        try: src.close()
        except: pass
        try: dst.close()
        except: pass

def handle(client):
    try:
        remote = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        remote.connect(('$COMPUTE_NODE', $NODE_PORT))
    except:
        client.close()
        return
    threading.Thread(target=pipe, args=(client, remote), daemon=True).start()
    threading.Thread(target=pipe, args=(remote, client), daemon=True).start()

server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.bind(('127.0.0.1', $LOGIN_PORT))
server.listen(50)
while True:
    sock, _ = server.accept()
    threading.Thread(target=handle, args=(sock,), daemon=True).start()
" &
PROXY_PID=$!

FINAL_URL="http://localhost:${LOGIN_PORT}/lab?token=${TOKEN}"

# Limpa a tela e entrega o link
clear
echo "=============================================================================="
echo "🎉 JUPYTER LAB PRONTO PARA USO!"
echo "=============================================================================="
echo "📍 Máquina alocada : $COMPUTE_NODE"
echo "🏷️  Partição         : $PARTITION"
echo "⏱️  Duração máxima   : $TIME_LIMIT"
echo ""
echo "🔗 CLIQUE NO LINK ABAIXO PARA ACESSAR:"
echo "   $FINAL_URL"
echo ""
echo "🛑 Pressione [Ctrl + C] para encerrar o Jupyter e liberar a máquina."
echo "=============================================================================="

# Mantém o script ativo enquanto o job do SLURM estiver executando
while squeue -j "$SLURM_JOB_ID" -h &>/dev/null; do
    sleep 2
done
