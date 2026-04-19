#!/bin/bash

GREEN='\033[0;32m'
BLUE='\033[0;34m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m'

# ====================        ====================
LEECHER_COUNT=2
BIND_CPU=0              
SERVER_CORES_COUNT=4    
SEEDER_CORES_COUNT=1    
LEECHER_CORES_COUNT=1   
TOTAL_CORES_OVERRIDE=0  

# ====================         ====================
LAN_IP="127.0.0.2"
WAN_IP="127.0.0.3"
LAN_BANDWIDTH="10000mbit"  # 127.0.0.2      
WAN_BANDWIDTH="1000mbit"   # 127.0.0.3      

LAN_DELAY="1ms"           # 127.0.0.2      
WAN_DELAY="100ms"          # 127.0.0.3      

#    root    (   tc   )
if [[ $EUID -ne 0 ]]; then
   echo -e "${RED}[Error] This script must be run as root to configure network bandwidth and latency.${NC}" 
   exit 1
fi

# ====================        ====================
print_help() {
    echo -e "${YELLOW}Usage: $0 [OPTIONS]${NC}"
    echo "Options:"
    echo "  -l,  --leechers <num>      Number of Leecher nodes (default: 2)"
    echo "  -b,  --bind                Enable CPU affinity binding (taskset)"
    echo "       --server-cores <num>  Number of CPU cores dedicated to Server (default: 4)"
    echo "       --seeder-cores <num>  Number of CPU cores dedicated to Seeder (default: 1)"
    echo "       --leecher-cores <num> Number of CPU cores dedicated to EACH Leecher (default: 1)"
    echo "       --total-cores <num>   FORCE override total system cores (bypass nproc limit)"
    echo "  -h,  --help                Show this help message"
}

# ====================         ====================
while [[ "$#" -gt 0 ]]; do
    case $1 in
        -l|--leechers) LEECHER_COUNT="$2"; shift ;;
        -b|--bind) BIND_CPU=1 ;;
        --server-cores) SERVER_CORES_COUNT="$2"; shift ;;
        --seeder-cores) SEEDER_CORES_COUNT="$2"; shift ;;
        --leecher-cores) LEECHER_CORES_COUNT="$2"; shift ;;
        --total-cores) TOTAL_CORES_OVERRIDE="$2"; shift ;;
        -h|--help) print_help; exit 0 ;;
        *) echo -e "${RED}[Error] Unknown parameter passed: $1${NC}"; print_help; exit 1 ;;
    esac
    shift
done

# ====================    TC       IP ====================
setup_network_emulation() {
    echo -e "${BLUE}[Network] Setting up IP aliases, bandwidth, and LATENCY limitation...${NC}"
    
    #      TCP          +    (Long Fat Network)
    sysctl -w net.core.rmem_max=33554432 2>/dev/null
    sysctl -w net.core.wmem_max=33554432 2>/dev/null
    sysctl -w net.ipv4.tcp_rmem="4096 87380 33554432" 2>/dev/null
    sysctl -w net.ipv4.tcp_wmem="4096 65536 33554432" 2>/dev/null
    sysctl -w net.ipv4.tcp_window_scaling=1 2>/dev/null

    ip addr add $LAN_IP/32 dev lo 2>/dev/null
    ip addr add $WAN_IP/32 dev lo 2>/dev/null

    #        (              limit     )
    ethtool -K lo tso off gso off gro off ufo off 2>/dev/null

    tc qdisc del dev lo root 2>/dev/null

    tc qdisc add dev lo root handle 1: htb default 10 r2q 10000

    #    burst                  TCP      
    tc class add dev lo parent 1:1 classid 1:1 htb rate $LAN_BANDWIDTH burst 2m cburst 2m
    tc class add dev lo parent 1:2 classid 1:2 htb rate $WAN_BANDWIDTH burst 2m cburst 2m

    # ========      (netem) ========
    #           limit 100000     1000       100ms              
    tc qdisc add dev lo parent 1:1 handle 10: netem delay $LAN_DELAY limit 100000
    tc qdisc add dev lo parent 1:2 handle 20: netem delay $WAN_DELAY limit 100000

    tc filter add dev lo protocol ip parent 1:0 prio 1 u32 match ip src $WAN_IP flowid 1:2
    tc filter add dev lo protocol ip parent 1:0 prio 1 u32 match ip dst $WAN_IP flowid 1:2

    tc filter add dev lo protocol ip parent 1:0 prio 2 u32 match ip src $LAN_IP flowid 1:1
    tc filter add dev lo protocol ip parent 1:0 prio 2 u32 match ip dst $LAN_IP flowid 1:1

    echo -e "${GREEN}[Network] Rules Applied:"
    echo -e "          LAN ($LAN_IP) -> Bandwidth: $LAN_BANDWIDTH, Latency: $LAN_DELAY"
    echo -e "          WAN ($WAN_IP) -> Bandwidth: $WAN_BANDWIDTH, Latency: $WAN_DELAY${NC}"
}

cleanup_network() {
    echo -e "${BLUE}[Network] Cleaning up TC rules and IP aliases...${NC}"
    tc qdisc del dev lo root 2>/dev/null
    
    #     1                       
    ethtool -K lo tso on gso on gro on 2>/dev/null
    
    ip addr del $LAN_IP/32 dev lo 2>/dev/null
    ip addr del $WAN_IP/32 dev lo 2>/dev/null
}

#         
trap cleanup_network EXIT

#       
setup_network_emulation

# ====================        &      ====================
if [[ "$BIND_CPU" -eq 1 ]]; then
    if [ "$TOTAL_CORES_OVERRIDE" -gt 0 ]; then
        TOTAL_CORES=$TOTAL_CORES_OVERRIDE
    else
        TOTAL_CORES=$(nproc)
    fi
    echo -e "${BLUE}[System] CPU Affinity Binding Enabled. Total system cores used: ${TOTAL_CORES}${NC}"
    echo -e "${BLUE}[System] Allocation -> Server: ${SERVER_CORES_COUNT} | Seeder: ${SEEDER_CORES_COUNT} | Each Leecher: ${LEECHER_CORES_COUNT}${NC}"
else
    echo -e "${BLUE}[System] CPU Affinity Binding Disabled. (Relying on OS scheduling)${NC}"
fi

echo -e "${BLUE}[System] Configuration: 1 Server, 1 Seeder, ${LEECHER_COUNT} Leechers.${NC}"
echo -e "${BLUE}[System] Cleaning up old processes...${NC}"
pkill -f "bin/p2p"
sleep 1

# ====================      C++     ====================
HEADER_FILE="./include/common.h"
if [ -f "$HEADER_FILE" ]; then
    echo -e "${BLUE}[System] Updating MAXCLIENT to ${LEECHER_COUNT} in ${HEADER_FILE}...${NC}"
    sed -i "s/const int MAXCLIENT = [0-9]*;/const int MAXCLIENT = ${LEECHER_COUNT};/g" "$HEADER_FILE"
fi

# ====================      config.txt ====================
#     Server    WAN IP, Seeder   Leechers    LAN IP
echo -e "${BLUE}[System] Generating config.txt...${NC}"
cat <<EOF > config.txt
1 0 $WAN_IP 9000
2 1 $LAN_IP 9001
EOF
START_ID=3
for (( i=1; i<=LEECHER_COUNT; i++ )); do
    NODE_ID=$((START_ID + i - 1))
    PORT=$((9000 + NODE_ID - 1))
    echo "$NODE_ID 2 $LAN_IP $PORT" >> config.txt
done

# ====================    ====================
echo -e "${BLUE}[System] Building project...${NC}"
mkdir -p build && cd build
cmake .. > /dev/null && make -j4 > /dev/null
if [ $? -ne 0 ]; then echo -e "${RED}[Error] Build failed.${NC}"; exit 1; fi
cd ..

mkdir -p logs
BIN_PATH="./build/bin/p2p"
PIDS_ARRAY=()
LOG_FILES=()

# ==================== CPU        ====================
CURRENT_CORE=0
NEXT_CORES_STR=""  

generate_next_cores() {
    local request_count=$1
    local cores=""
    
    local actual_count=$request_count
    if [ "$actual_count" -gt "$TOTAL_CORES" ]; then
        actual_count=$TOTAL_CORES
    fi

    for (( c=0; c<actual_count; c++ )); do
        local core_idx=$(( (CURRENT_CORE + c) % TOTAL_CORES ))
        if [ -z "$cores" ]; then cores="$core_idx"
        else cores="$cores,$core_idx"
        fi
    done
    
    CURRENT_CORE=$(( (CURRENT_CORE + actual_count) % TOTAL_CORES ))
    NEXT_CORES_STR="$cores"
}

# ==================== 1.    Server ====================
SERVER_CMD="$BIN_PATH"
if [[ "$BIND_CPU" -eq 1 ]]; then
    generate_next_cores "$SERVER_CORES_COUNT"
    SERVER_CORES="$NEXT_CORES_STR"
    SERVER_CMD="taskset -c $SERVER_CORES $BIN_PATH"
    echo -e "${YELLOW}[System] Server bound to CPU core(s): $SERVER_CORES${NC}"
fi
echo -e "${GREEN}[Start] Launching Server (ID: 1, WAN)...${NC}"
$SERVER_CMD 1 > logs/server.log 2>&1 &
PIDS_ARRAY+=($!)
LOG_FILES+=("logs/server.log")
sleep 0.1

# ==================== 2.    Seeder ====================
SEEDER_CMD="$BIN_PATH"
if [[ "$BIND_CPU" -eq 1 ]]; then
    generate_next_cores "$SEEDER_CORES_COUNT"
    SEEDER_CORES="$NEXT_CORES_STR"
    SEEDER_CMD="taskset -c $SEEDER_CORES $BIN_PATH"
    echo -e "${YELLOW}[System] Seeder bound to CPU core(s): $SEEDER_CORES${NC}"
fi
echo -e "${GREEN}[Start] Launching Seeder (ID: 2, LAN)...${NC}"
$SEEDER_CMD 2 > logs/seeder.log 2>&1 &
PIDS_ARRAY+=($!)
LOG_FILES+=("logs/seeder.log")
sleep 0.1

# ==================== 3.    Leechers ====================
for (( i=1; i<=LEECHER_COUNT; i++ ))
do
    NODE_ID=$((START_ID + i - 1))
    LEECHER_CMD="$BIN_PATH"
    
    if [[ "$BIND_CPU" -eq 1 ]]; then
        generate_next_cores "$LEECHER_CORES_COUNT"
        LEECHER_CORES="$NEXT_CORES_STR"
        LEECHER_CMD="taskset -c $LEECHER_CORES $BIN_PATH"
        echo -e "${YELLOW}[System] Leecher $i bound to CPU core(s): $LEECHER_CORES${NC}"
    fi
    
    echo -e "${GREEN}[Start] Launching Leecher $i (ID: $NODE_ID, LAN)...${NC}"
    $LEECHER_CMD $NODE_ID > logs/leecher${i}.log 2>&1 &
    PIDS_ARRAY+=($!)
    LOG_FILES+=("logs/leecher${i}.log")
    sleep 0.5
done

ALL_PIDS=$(IFS=,; echo "${PIDS_ARRAY[*]}")
echo -e "\n${BLUE}[System] All nodes started.${NC}"
echo -e "${YELLOW}[System] Press ENTER to stop all services and view results...${NC}"

# ====================      (         ) ====================
NET_LOG="logs/network_traffic_${LEECHER_COUNT}_leechers.csv"
LATENCY_LOG="logs/max_latency_summary_${LEECHER_COUNT}_leechers.txt"

monitor_system() {
    local PIDS=$1
    echo "Time, Download(KB/s), Upload(KB/s)" > "$NET_LOG"
    read rx1 tx1 < <(awk 'NR>2 {rx+=$2; tx+=$10} END {print rx, tx}' /proc/net/dev)
    while true; do
        #    CPU   
        CPU_OUT=$(pidstat -p "$PIDS" 1 1 | grep -E "^[0-9]|UID|PID" | grep -v "^$")
        
        #              ( KB   MB)
        # RSS:       (    )  VSZ:       
        MEM_OUT=$(ps -p "$PIDS" -o pid,rss,vsz,%mem --no-headers 2>/dev/null | awk '{printf "PID: %-7s | RSS (  ): %7.2f MB | VSZ (  ): %7.2f MB |     : %5.1f%%\n", $1, $2/1024, $3/1024, $4}')

        read rx2 tx2 < <(awk 'NR>2 {rx+=$2; tx+=$10} END {print rx, tx}' /proc/net/dev)
        rx_rate=$(( (rx2 - rx1) / 1024 )); tx_rate=$(( (tx2 - tx1) / 1024 ))
        TIME_STR=$(date '+%H:%M:%S')

        echo -e "\n=========================================================="
        echo -e "${YELLOW}[${TIME_STR}] Network (All dev): ⬇ ${rx_rate} KB/s | ⬆ ${tx_rate} KB/s${NC}"
        
        echo -e "${GREEN}CPU Usage:${NC}\n$CPU_OUT"
        
        #       
        echo -e "${BLUE}Memory Usage:${NC}\n$MEM_OUT"
        
        echo "${TIME_STR}, ${rx_rate}, ${tx_rate}" >> "$NET_LOG"
        rx1=$rx2; tx1=$tx2
    done
}

monitor_system "$ALL_PIDS" &
MONITOR_PID=$!
read

# ====================      ====================
echo -e "\n${BLUE}[System] Stopping all nodes and monitors...${NC}"
kill $MONITOR_PID 2>/dev/null
kill "${PIDS_ARRAY[@]}" 2>/dev/null
pkill -f "bin/p2p"
sleep 1
# tc          trap EXIT              

# ====================        ====================
echo -e "\n${YELLOW}[System] Analyzing logs for maximum function latencies...${NC}"
cat "${LOG_FILES[@]}" 2>/dev/null | awk '
BEGIN {
    print "========================================================================"
    print "                 --- Maximum Function Latency Summary ---               "
    print "------------------------------------------------------------------------"
    printf "%-15s | %-15s | %s\n", "Function", "Max Duration(us)", "Found in NodeID"
    print "----------------+-----------------+-----------------"
    count = 0
}
/--- Node [0-9]+ / {
    for(i=1; i<=NF; i++) { if ($i == "Node") { curr_node = $(i+1); break } }
}
/\|/ && !/Function/ && !/\+/ && !/---/ {
    func_name = $1; duration = $NF  
    if (duration ~ /^[0-9]+$/) {
        if (!(func_name in max_dur)) { order[++count] = func_name; max_dur[func_name] = -1 }
        if (duration > max_dur[func_name]) { max_dur[func_name] = duration; max_node[func_name] = curr_node }
    }
}
END {
    if (count == 0) print "No latency data found in logs."
    else { for (i = 1; i <= count; i++) { f = order[i]; printf "%-15s | %-15s | Node %s\n", f, max_dur[f], max_node[f] } }
    print "========================================================================"
}
' | tee "$LATENCY_LOG"

echo -e "\n${GREEN}[System] Success! Check logs in ${LATENCY_LOG}${NC}"