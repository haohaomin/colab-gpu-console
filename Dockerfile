FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring \
    COLAB_CONSOLE_HOST=0.0.0.0 \
    COLAB_CONSOLE_PORT=18888 \
    LOCAL_FORWARD_BIND=0.0.0.0 \
    HOME=/home/colab \
    TZ=UTC

ARG RCLONE_VERSION=1.76.1
ARG RCLONE_SHA256_AMD64=76e009a1d5d9325eeec3f9e0f6140c48f7b06a8cc66cec4d8ce8f1024ffa6c31
ARG RCLONE_SHA256_ARM64=3eef4b7ed3f71f9d8c37ab63939caafb35f61441819bb91c53b4ce5c1181c698

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       bash \
       ca-certificates \
       curl \
       openssh-client \
       procps \
       tini \
       tzdata \
       unzip \
    && ARCH="$(dpkg --print-architecture)" \
    && case "${ARCH}" in \
         amd64) EXPECTED_SHA="${RCLONE_SHA256_AMD64}" ;; \
         arm64) EXPECTED_SHA="${RCLONE_SHA256_ARM64}" ;; \
         *) echo "Unsupported architecture: ${ARCH}" >&2; exit 1 ;; \
       esac \
    && curl -fsSL -o /tmp/rclone.zip "https://downloads.rclone.org/v${RCLONE_VERSION}/rclone-v${RCLONE_VERSION}-linux-${ARCH}.zip" \
    && echo "${EXPECTED_SHA}  /tmp/rclone.zip" | sha256sum -c - \
    && unzip -qo /tmp/rclone.zip -d /tmp/rclone-extract \
    && install -m 0755 "/tmp/rclone-extract/rclone-v${RCLONE_VERSION}-linux-${ARCH}/rclone" /usr/local/bin/rclone \
    && rm -rf /tmp/rclone.zip /tmp/rclone-extract /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 --shell /bin/bash colab

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=colab:colab app ./app
COPY --chown=colab:colab web ./web
COPY --chown=colab:colab scripts ./scripts
COPY --chown=colab:colab colab.sh ./colab.sh

RUN chmod +x /app/colab.sh /app/scripts/ninfer/*.sh /app/scripts/ninfer/colab_api_assign.py \
    && mkdir -p /app/private/logs /app/private/credentials \
       /home/colab/.config/colab-cli \
       /home/colab/.local/share/python_keyring \
       /home/colab/.ssh \
    && chmod 700 /home/colab/.ssh \
    && chown -R colab:colab /app/private /home/colab

USER colab
WORKDIR /app

EXPOSE 18888 18080
VOLUME ["/app/private", "/home/colab/.config/colab-cli", "/home/colab/.local/share/python_keyring", "/home/colab/.ssh"]

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
  CMD curl -fsS http://127.0.0.1:18888/healthz >/dev/null || exit 1

ENTRYPOINT ["tini", "--"]
CMD ["python3", "-B", "app/server.py"]
