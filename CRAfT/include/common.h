#ifndef COMMON_H
#define COMMON_H

#include <string>
#include <vector>
#include <map>
#include <iostream>
#include <mutex>
#include <thread>
#include "seal/seal.h"

#include <sys/file.h>
#include <fcntl.h>
#include <unistd.h>
using namespace std;
using namespace seal;
class FileLock {
    int fd;
public:
    FileLock(const char* file) {
        fd = open(file, O_CREAT | O_RDWR, 0666);
        flock(fd, LOCK_EX); //     
    }
    ~FileLock() {
        if (fd >= 0) {
            flock(fd, LOCK_UN); //    
            close(fd);
        }
    }
};
enum MsgType {
    MSG_HELLO = 1,
    MSG_KEYS,
    MSG_SERVER_KEYS_RESP,
    // MSG_POOL_REQ,
    // MSG_QK_POOL_REQ,
    MSG_INPUT_MLP_LEECHER_REQ,
    MSG_MLP_LEECHER_REQ,
    // MSG_BATCH_CALC_REQ,
    MSG_MLP_SEEDER_REQ,
    // MSG_QK_BATCH_CALC_REQ,
    // MSG_BATCH_CALC_RESP,
    MSG_MLP_SERVER_RESP,
    // MSG_QK_BATCH_CALC_RESP,
    // MSG_POOL_RESULT,
    MSG_MLP_SEEDER_RESP,
    // MSG_QK_POOL_RESULT,
    MSG_Q_MUL_K_DIRECT_LEECHER_FINAL_REQ,

    MSG_ERF_DIRECT_LEECHER_REQ,
    MSG_ERF_DIRECT_SERVER_RESP,
    MSG_GELU_DIRECT_LEECHER_REQ,
    MSG_GELU_DIRECT_SERVER_RESP,
    // MSG_EXP_DIRECT_LEECHER_REQ,
    // MSG_EXP_DIRECT_SERVER_RESP,
    MSG_SOFTMAX_DIRECT_LEECHER_REQ,
    MSG_SOFTMAX_DIRECT_SERVER_RESP,
    MSG_QK_MUL_V_DIRECT_LEECHER_REQ,
    MSG_QK_MUL_V_DIRECT_SERVER_RESP,
    MSG_QKV_DIRECT_LEECHER_FINAL_REQ, 
    MSG_DIRECT_SEEDER_REQ,
    MSG_DIRECT_SEEDER_RESP
};

struct PacketHeader {
    int type;
    int sender_id;
    size_t size;
};

struct NodeInfo {
    int id;
    int role;
    string ip;
    int port;
};

extern map<int, NodeInfo> g_nodes;
extern mutex g_nodes_mutex;

SEALContext get_context();
SEALContext get_context_alt();
SEALContext get_context_sin();

double get_scale();
double get_scale_alt();
double get_scale_sin();
int test();
int test2();

void load_config(const string& file);
const char* get_msg_name(int type);

template<typename T>
void print(const std::vector<T>& v) {
    std::cout << "[";
    for(size_t i = 0; i < v.size(); ++i) {
        std::cout << v[i];
        if(i != v.size() - 1) std::cout << ", ";
    }
    std::cout << "]\n";
}
template<typename T>
void print(const std::vector<std::vector<T>>& v) {
    std::cout << "[\n";
    for(const auto& inner : v) {
        std::cout << "  ";
        print(inner);
    }
    std::cout << "]\n";
}
long long get_absolute_microseconds();

inline size_t wanData = 0;
inline size_t lanData = 0;

const bool PRINTTENSOR = !true;
const int EXPITER = 1;
const int DIVITER = EXPITER;

const int TOKENSIZE = 128;
const int EMBEDDINGSIZE = 768;

const int MAXCLIENT = 1;

const int COEFFENCODESLOT = 8192;
const int HEAD = 12;
const int STARTID = 3;
const vector<double> coff = {1.618406748585, 1.537161774619, 1.000447276066};
// const vector<double> coff = {1, 1, 1};
const vector<double> softmaxcoff = {1, 1, 1, 1};

#endif
