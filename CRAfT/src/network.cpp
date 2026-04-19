#include "../include/network.h"
#include <sys/socket.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <cstring>
#include <iostream>

int connect_to(string ip, int port) {
    int sock = socket(AF_INET, SOCK_STREAM, 0);
    if (sock < 0) return -1;
    
    sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    
    if (inet_pton(AF_INET, ip.c_str(), &addr.sin_addr) <= 0) {
        close(sock);
        return -1;
    }
    
    if (connect(sock, (sockaddr*)&addr, sizeof(addr)) < 0) {
        close(sock);
        return -1;
    }
    
    return sock;
}

void send_n(int fd, const char* buf, size_t n) {
    size_t total = 0;
    while (total < n) {
        ssize_t sent = write(fd, buf + total, n - total);
        if (sent <= 0) break;
        total += sent;
    }
}

size_t recv_n(int fd, char* buf, size_t n) {
    size_t total = 0;
    while (total < n) {
        ssize_t r = read(fd, buf + total, n - total);
        if (r <= 0) return total;
        total += r;
    }
    return total;
}

void send_packet(int fd, int type, int sender_id, const string& data) {
    PacketHeader h;
    h.type = type;
    h.sender_id = sender_id;
    h.size = data.size();
    
    send_n(fd, (char*)&h, sizeof(h));
    if (h.size > 0) {
        send_n(fd, data.data(), h.size);
    }
}

PacketHeader recv_header(int fd) {
    PacketHeader h;
    size_t r = recv_n(fd, (char*)&h, sizeof(h));
    if (r < sizeof(h)) {
        h.type = -1;
    }
    return h;
}

string recv_body(int fd, size_t size) {
    if (size == 0) return "";
    
    vector<char> buffer(size);
    size_t r = recv_n(fd, buffer.data(), size);
    if (r < size) return "";
    
    return string(buffer.data(), size);
}

int setup_server_socket(int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    
    sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(port);
    
    int opt = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    
    if (bind(fd, (sockaddr*)&addr, sizeof(addr)) < 0) {
        close(fd);
        return -1;
    }
    
    if (listen(fd, 10) < 0) {
        close(fd);
        return -1;
    }
    
    return fd;
}
