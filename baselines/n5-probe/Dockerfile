FROM quay.io/ascend/vllm-omni@sha256:6ee744c8c430e2510a73b0a4c6eae61c689c68c0282b3a73697e592b4ca3824b
ENV PYTHONNOUSERSITE=1
COPY --chmod=0755 start.sh /usr/local/bin/start.sh
COPY --chmod=0644 candidate-source.zip /usr/local/bin/candidate-source.zip
CMD ["/usr/local/bin/start.sh"]
