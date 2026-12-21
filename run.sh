#!/bin/bash

podman run --rm -it \
    --env OPENAI_API_KEY \
    --cap-drop=ALL \
    --security-opt=no-new-privileges \
    --read-only \
    -v "$PWD:/app:ro" \
    scientific-rag
