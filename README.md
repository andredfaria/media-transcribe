# media-transcribe

API de transcrição de áudio e vídeo usando [faster-whisper](https://github.com/SYSTRAN/faster-whisper) e FastAPI. Roda localmente ou em qualquer VPS via Docker, sem depender de serviços externos ou chaves da OpenAI.

## Funcionalidades

- Transcrição de arquivos de **áudio** (`.mp3`, `.wav`, `.ogg`, `.flac`, `.m4a`, `.aac`)
- Transcrição de arquivos de **vídeo** (`.mp4`, `.mkv`, `.webm`, `.mov`, `.avi`) com extração de áudio automática via FFmpeg
- Autenticação por **API key** no header `X-API-Key`
- Modelo e dispositivo configuráveis por variável de ambiente
- Limite de upload configurável (padrão: 200 MB)
- Endpoint de health check para monitoramento

## Endpoints

### `GET /health`

Sem autenticação. Retorna o status da API e o modelo carregado.

```json
{ "status": "ok", "model": "base" }
```

### `POST /transcribe`

Requer header `X-API-Key`. Recebe um arquivo de áudio ou vídeo e retorna a transcrição.

**Request:** `multipart/form-data` com campo `audio`

**Response:**
```json
{ "text": "transcrição completa aqui", "duration": 12.4 }
```

**Erros:**
| Código | Motivo |
|--------|--------|
| 401 | API key ausente ou inválida |
| 413 | Arquivo maior que o limite |
| 415 | Formato não suportado |
| 500 | Erro de transcrição ou FFmpeg não disponível |

## Configuração

Crie um arquivo `.env` baseado no `.env.example`:

```env
API_KEY=sua-chave-secreta-aqui
WHISPER_MODEL=base
WHISPER_DEVICE=cpu
WHISPER_COMPUTE_TYPE=int8
UPLOAD_LIMIT_MB=200
```

### Modelos disponíveis

| Modelo | RAM aprox. | Velocidade | Precisão |
|--------|-----------|------------|----------|
| `tiny` | ~1 GB | Muito rápida | Básica |
| `base` | ~1 GB | Rápida | Boa |
| `small` | ~2 GB | Moderada | Melhor |
| `medium` | ~5 GB | Lenta | Alta |
| `large` | ~10 GB | Muito lenta | Máxima |

> Na primeira execução, o modelo é baixado automaticamente (~150 MB para `base`).

## Uso com Docker (recomendado)

```bash
# 1. Clone o repositório
git clone https://github.com/SEU_USER/media-transcribe.git
cd media-transcribe

# 2. Crie o arquivo .env
cp .env.example .env
# Edite .env e defina sua API_KEY

# 3. Suba o container
docker compose up -d

# 4. Teste
curl http://localhost:8000/health
```

## Uso sem Docker

**Pré-requisitos:** Python 3.11+, FFmpeg instalado no sistema

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

## Exemplos de uso

**Transcrever um áudio:**
```bash
curl -X POST http://localhost:8000/transcribe \
  -H "X-API-Key: sua-chave" \
  -F "audio=@gravacao.mp3"
```

**Transcrever um vídeo:**
```bash
curl -X POST http://localhost:8000/transcribe \
  -H "X-API-Key: sua-chave" \
  -F "audio=@aula.mp4"
```

**Resposta:**
```json
{
  "text": "Olá, seja bem-vindo ao curso.",
  "duration": 3.24
}
```

## Deploy no EasyPanel

1. Crie um novo app no EasyPanel apontando para este repositório
2. Configure as variáveis de ambiente (`API_KEY`, `WHISPER_MODEL`, etc.)
3. O EasyPanel usará o `docker-compose.yml` para subir o serviço automaticamente
4. Configure o health check para `GET /health`

## Desenvolvimento e testes

```bash
# Instalar dependências de desenvolvimento
pip install -r requirements.txt

# Rodar testes
pytest tests/ -v
```

## Stack

- [FastAPI](https://fastapi.tiangolo.com/) — framework web
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) — transcrição com Whisper otimizado (CTranslate2)
- [FFmpeg](https://ffmpeg.org/) — extração de áudio de vídeos
- [Docker](https://www.docker.com/) — containerização

## Licença

MIT
