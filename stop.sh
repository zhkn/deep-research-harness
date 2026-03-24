#!/bin/bash
echo "正在停止应用..."
#!/bin/bash
[ -f "/home/admin/stop_before.sh" ] && bash /home/admin/stop_before.sh
# 此脚本必须在/home/admin下，为应用的停止脚本
SERVER_NAME="risk-deep-research"
pgrep $SERVER_NAME && { pkill $SERVER_NAME && echo "$SERVER_NAME stop success"; } || echo "$SERVER_NAME is not running"
[ -f "/home/admin/stop_after.sh" ] && bash /home/admin/stop_after.sh
echo "停止命令已执行"