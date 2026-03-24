#!/bin/bash
echo "启动"
#!/bin/bash
[ -f "/home/admin/start_before.sh" ] && bash /home/admin/start_before.sh
# 此脚本必须在/home/admin下，为应用的启动脚本
SERVER_NAME="risk-deep-research"
export PYTHONPATH="/opt/python:$PYTHONPATH"
export REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-bundle.crt
export SSL_CERT_FILE=/etc/ssl/certs/ca-bundle.crt
RUNCMD="python /opt/python/main_fastapi.py >> /export/Logs/risk-deep-research.log 2>&1"
pgrep $SERVER_NAME && echo "$SERVER_NAME is running" || { $RUNCMD && echo "$SERVER_NAME start success"; }
[ -f "/home/admin/start_after.sh" ] && bash /home/admin/start_after.sh

