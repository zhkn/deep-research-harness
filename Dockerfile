# 使用ENV关键字，设置环境变量
ENV LANG=en_US.UTF-8
ENV LOG_DIR=/export/Logs

# 部署应用
ARG app_dir="/opt/python"
RUN mkdir -p ${app_dir}
RUN chown -R admin:admin ${app_dir}
COPY main_fastapi.py ${app_dir}
COPY api ${app_dir}/api
COPY core ${app_dir}/core
COPY pipeline ${app_dir}/pipeline
COPY report ${app_dir}/report
COPY prompts ${app_dir}/prompts
COPY modules ${app_dir}/modules
COPY tools ${app_dir}/tools
COPY harness ${app_dir}/harness
COPY configs ${app_dir}/configs
COPY benchmark_evaluator.py benchmark_suite.py report_generation_utils.py ${app_dir}/
COPY research_brief_utils.py researcher_loop_utils.py structured_findings_utils.py ${app_dir}/
COPY .env ${app_dir}

# 设置文件和目录权限
RUN find ${app_dir} -type d -exec chmod 755 {} \; && \
    find ${app_dir} -type f -name "*.py" -exec chmod 644 {} \; && \
    chmod 600 ${app_dir}/.env 2>/dev/null || true && \
    chmod 644 ${app_dir}/main_fastapi.py && \
    chown -R admin:admin ${app_dir}

# 拷贝启动、停止脚本拷贝到镜像里（必须）
ADD start.sh stop.sh /home/admin/

# 把start_container.sh拷贝到镜像里（必须）
ADD start_container.sh /home/admin/

# 脚本赋权（必须）
RUN chown admin:admin /home/admin/{start,stop,start_container}.sh && \
    chmod +x /home/admin/{start,stop,start_container}.sh

# ENTRYPOINT必须要有，且必须要有以下内容（必须）
ENTRYPOINT bash /home/admin/start_container.sh && sleep 9999999d
