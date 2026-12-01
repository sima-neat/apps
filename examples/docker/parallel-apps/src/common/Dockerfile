# Image of one Apps example, built by parallel-apps.sh from the installed Apps bundle or an
# Apps checkout. BINARY is the example's executable, relative to that root.
#
# The image holds the example's binary, its src/common files and config, the shared label
# files, and its model. The DevKit's installed Neat and system libraries are mounted read-only
# when the container starts, so the container uses the same Neat as a normal run on the DevKit.
FROM scratch

ARG EXAMPLE
ARG BINARY
ARG CONTAINER

# GStreamer keeps its plugin cache under HOME; /tmp is the container's writable tmpfs.
ENV PATH=/usr/bin:/bin HOME=/tmp

# The working directory mirrors the Apps root, so a config's label path, which is read from the
# working directory, resolves as it does there: support/labels/<file> for a shared label set,
# examples/<category>/<name>/src/common/<file> for one only this example uses.
WORKDIR /apps
COPY ${BINARY} /app
COPY examples/${EXAMPLE}/src/common/ examples/${EXAMPLE}/src/common/
COPY support/labels/ support/labels/
COPY models/${CONTAINER}/ models/

# ENTRYPOINT cannot expand a build argument, so the config goes to a fixed path as well. That
# path keeps the five directories an example's config has under the Apps root, because a
# relative model.path starts at the config file: ../../../../../models/ then lands on this
# image's /apps/models/, where the container's model folder is copied.
COPY examples/${EXAMPLE}/src/common/config.yaml examples/container/app/src/common/config.yaml
ENTRYPOINT ["/app", "--config", "examples/container/app/src/common/config.yaml"]
