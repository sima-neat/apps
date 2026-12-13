# Image of one Apps example, built by parallel-apps.sh from the installed Apps bundle or an
# Apps checkout. BINARY is the example's executable, relative to that root.
#
# It holds the example's binary, its src/common files and config, support/labels/, and its
# model, and mounts the DevKit's installed Neat and system libraries read-only at startup.
FROM scratch

ARG EXAMPLE
ARG BINARY
ARG CONTAINER

# GStreamer keeps its plugin cache under HOME; /tmp is the container's writable tmpfs.
ENV PATH=/usr/bin:/bin HOME=/tmp

# The working directory mirrors the Apps root, so a config's label path, read from the working
# directory, resolves as it does there.
WORKDIR /apps
COPY ${BINARY} /app
COPY examples/${EXAMPLE}/src/common/ examples/${EXAMPLE}/src/common/
COPY support/labels/ support/labels/
COPY models/${CONTAINER}/ models/

# ENTRYPOINT cannot expand a build argument, so keep this fixed path at an example config's
# depth: a relative model.path starts at the config file and has to reach /apps/models.
COPY examples/${EXAMPLE}/src/common/config.yaml examples/container/app/src/common/config.yaml
ENTRYPOINT ["/app", "--config", "examples/container/app/src/common/config.yaml"]
