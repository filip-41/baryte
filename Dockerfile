# syntax=docker/dockerfile:1.7

# Multi-stage OCI image for stury (Rust 1.0).
#
# Modes:
#   1. Source build (default target `runtime`):
#        docker build -t stury .
#   2. Prebuilt static musl binary (fast multi-arch release target `release`):
#        docker buildx build --target release --platform linux/amd64,linux/arm64 \
#          --build-arg VERSION=1.0.0 --build-arg BINARY_DIR=dist-docker .

ARG VERSION=0.0.1-dev
ARG REVISION=""
ARG CREATED=""

# ---------------------------------------------------------------------------
# Stage 1: Build a fully static musl binary from source with Rust 1.89+
# ---------------------------------------------------------------------------
FROM rust:1.89-bookworm AS builder

ARG TARGETARCH
ARG VERSION

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update -qq \
    && apt-get install -y --no-install-recommends \
       binutils musl-tools pkg-config \
    && rm -rf /var/lib/apt/lists/* \
    && case "${TARGETARCH}" in \
         amd64) target="x86_64-unknown-linux-musl" ;; \
         arm64) target="aarch64-unknown-linux-musl" ;; \
         *) echo "unsupported TARGETARCH: ${TARGETARCH}" >&2; exit 1 ;; \
       esac \
    && rustup target add "${target}"

WORKDIR /src
COPY Cargo.toml Cargo.lock build.rs LICENSE THIRD_PARTY_NOTICES.md README.md ./
COPY crates ./crates
COPY src ./src

RUN set -euo pipefail \
    && case "${TARGETARCH}" in \
         amd64) target="x86_64-unknown-linux-musl" ;; \
         arm64) target="aarch64-unknown-linux-musl" ;; \
         *) echo "unsupported TARGETARCH: ${TARGETARCH}" >&2; exit 1 ;; \
       esac \
    && export CC="musl-gcc" \
    && export RUSTFLAGS="-C target-feature=+crt-static" \
    && cargo build --locked --profile release-cli --target "${target}" --bin stury \
    && mkdir -p /src/build \
    && cp "target/${target}/release-cli/stury" /src/build/stury \
    && strip /src/build/stury \
    && ! readelf -l /src/build/stury | grep -q 'INTERP' \
    && /src/build/stury --version

# ---------------------------------------------------------------------------
# Stage 2: Fast release image from prebuilt static musl binaries (scratch)
# ---------------------------------------------------------------------------
FROM scratch AS release

ARG TARGETARCH
ARG BINARY_DIR=dist-docker
ARG VERSION=0.0.1-dev
ARG REVISION=""
ARG CREATED=""

LABEL org.opencontainers.image.title="stury" \
      org.opencontainers.image.description="Multi-format structured data engine and CLI (sq, jq, SQL, JSONPath, XPath, CSS, lossless CST editing)" \
      org.opencontainers.image.url="https://github.com/filip-41/stury" \
      org.opencontainers.image.source="https://github.com/filip-41/stury" \
      org.opencontainers.image.documentation="https://github.com/filip-41/stury/blob/main/docs/cli.md" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${REVISION}" \
      org.opencontainers.image.created="${CREATED}"

COPY --chmod=0755 ${BINARY_DIR}/linux-${TARGETARCH}/stury /usr/local/bin/stury
COPY LICENSE THIRD_PARTY_NOTICES.md /usr/share/licenses/stury/

USER 65532:65532
ENTRYPOINT ["/usr/local/bin/stury"]

# ---------------------------------------------------------------------------
# Stage 3: Default minimal non-root scratch image from Stage 1 source build
# ---------------------------------------------------------------------------
FROM scratch AS runtime

ARG VERSION=0.0.1-dev
ARG REVISION=""
ARG CREATED=""

LABEL org.opencontainers.image.title="stury" \
      org.opencontainers.image.description="Multi-format structured data engine and CLI (sq, jq, SQL, JSONPath, XPath, CSS, lossless CST editing)" \
      org.opencontainers.image.url="https://github.com/filip-41/stury" \
      org.opencontainers.image.source="https://github.com/filip-41/stury" \
      org.opencontainers.image.documentation="https://github.com/filip-41/stury/blob/main/docs/cli.md" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${REVISION}" \
      org.opencontainers.image.created="${CREATED}"

COPY --from=builder --chmod=0755 /src/build/stury /usr/local/bin/stury
COPY --from=builder /src/LICENSE /src/THIRD_PARTY_NOTICES.md /usr/share/licenses/stury/

USER 65532:65532
ENTRYPOINT ["/usr/local/bin/stury"]
