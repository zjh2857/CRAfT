#ifndef NETWORK_H
#define NETWORK_H

#include <string>
#include "common.h"

int connect_to(string ip, int port);
void send_n(int fd, const char* buf, size_t n);
size_t recv_n(int fd, char* buf, size_t n);
void send_packet(int fd, int type, int sender_id, const string& data);
PacketHeader recv_header(int fd);
string recv_body(int fd, size_t size);
int setup_server_socket(int port);

#endif
