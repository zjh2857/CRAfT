#ifndef P2P_H
#define P2P_H

#include "common.h"
#include "network.h"

class Server {
private:
    int my_id;
    int port;
    map<int, int> node_sockets;
    map<int, RelinKeys> user_keys;
    map<int, vector<vector<int64_t>>> user_shares;
    map<int, int> mlp_stage;
    map<int, int> rounds;
    // vector<double> sin_coff = {2.03649015, 0.89943355, 0.93624403, 0.98239088, 1.03109559};
    vector<double> sin_coff = coff;
    vector<vector<double>> server_share_v_plain,server_share_qk_plain;
    vector<vector<double>> server_share_q_plain,server_share_k_plain;
    map<int,vector<vector<int64_t>>> server_share_qk_map;
    map<int,vector<vector<double>>> server_share_qkv_map;

    SEALContext context;
    Evaluator evaluator;

    KeyGenerator keygen;
    SecretKey sk;
    PublicKey pk;
    RelinKeys rlk;
    shared_ptr<Encryptor> encryptor;
    shared_ptr<Decryptor> decryptor;
    shared_ptr<CKKSEncoder> encoder;


    SEALContext context_alt;
    Evaluator evaluator_alt;
    shared_ptr<KeyGenerator> keygen_alt;
    SecretKey sk_alt;
    PublicKey pk_alt;
    RelinKeys rlk_alt;
    GaloisKeys glk_alt;          //            
    unordered_map<int, GaloisKeys> user_glk_keys; //                 (  user_keys[h.sender_id]   )
    shared_ptr<Encryptor> encryptor_alt;
    shared_ptr<Decryptor> decryptor_alt;
    shared_ptr<BatchEncoder> encoder_alt;


    SEALContext context_sin;
    Evaluator evaluator_sin;
    shared_ptr<BatchEncoder> encoder_sin;

    shared_ptr<KeyGenerator> keygen_sin;
    SecretKey sk_sin;
    PublicKey pk_sin;
    RelinKeys rlk_sin;
    shared_ptr<Encryptor> encryptor_sin;
    shared_ptr<Decryptor> decryptor_sin;
    mutex map_mutex;


public:
    Server(int id, int p);
    void start();
    void handle_client(int fd);
    void handle_hello(const PacketHeader& h, int fd);
    void handle_keys(const PacketHeader& h, const string& body, int fd);
    // void handle_batch_calc(const PacketHeader& h, const string& body, int fd);
    void handle_qk_calc(const PacketHeader& h, const string& body, int fd);
    // void handle_qk_batch_calc(const PacketHeader& h, const string& body, int fd);
    void handle_matrix_batch(const PacketHeader& h, const string& body, int fd);
    // void handle_exp_direct(const PacketHeader& h, const string& body, int fd);
    void handle_qk_mul_v_direct(const PacketHeader& h, const string& body, int fd);
    void handle_qkv_direct(const PacketHeader& h, const string& body, int fd);


    void handle_erf_direct(const PacketHeader& h, const string& body, int fd);
    void handle_gelu_direct(const PacketHeader& h, const string& body, int fd);

    void handle_softmax_direct(const PacketHeader& h, const string& body, int fd);

    void cleanup_client(int fd);
};

class Seeder {
private:
    int my_id;
    int port;
    map<int, int> leecher_sockets;
    map<int, RelinKeys> user_keys;
    SEALContext context;
    Evaluator evaluator;

    SEALContext context_alt;
    Evaluator evaluator_alt;

    SEALContext context_sin;
    Evaluator evaluator_sin;

    mutex map_mutex;
    int server_socket;

    struct PendingReq {
        int uid;
        Ciphertext ct;
    };
    vector<PendingReq> pool;
    vector<vector<Ciphertext>> cipher_pool;
    vector<vector<complex<double>>> q_pool;
    vector<vector<complex<double>>> k_pool;
    int qksize = 0;
    mutex pool_mutex;

    void process_batch(vector<PendingReq>& batch);
    void process_batch(vector<vector<Ciphertext>>& batch);

public:
    Seeder(int id, int p);
    void start();
    void handle_client(int fd);
    void handle_server_response();
    void process_hello(int fd, int id);
    void process_keys(int id, const string& body);
    void process_pool_req(int id, const string& body);
    void process_direct_req(int fd, int id, const string& body);
    // void process_qk_req(int id, const string& body);

    void cleanup_connection(int fd);

};

class Leecher {
private:
    int my_id;
    int port;
    SEALContext context;
    shared_ptr<KeyGenerator> keygen;
    SecretKey sk;
    PublicKey pk;
    RelinKeys rlk;
    shared_ptr<Encryptor> encryptor;
    shared_ptr<Decryptor> decryptor;
    shared_ptr<CKKSEncoder> encoder;
    shared_ptr<Evaluator> evaluator;


    SEALContext context_alt;
    shared_ptr<KeyGenerator> keygen_alt;
    SecretKey sk_alt;
    PublicKey pk_alt;
    RelinKeys rlk_alt;
    GaloisKeys glk_alt;          //            
    RelinKeys server_rlk_alt;    //                 
    GaloisKeys server_glk_alt;   //                

    shared_ptr<Encryptor> encryptor_alt;
    shared_ptr<Decryptor> decryptor_alt;
    shared_ptr<BatchEncoder> encoder_alt;
    Evaluator evaluator_alt;

    SEALContext context_sin;
    shared_ptr<KeyGenerator> keygen_sin;
    SecretKey sk_sin;
    PublicKey pk_sin;
    RelinKeys rlk_sin;
    shared_ptr<Encryptor> encryptor_sin;
    shared_ptr<Decryptor> decryptor_sin;
    shared_ptr<BatchEncoder> encoder_sin;
    Evaluator evaluator_sin;

    int server_socket;
    int seeder_socket;
    mutex socket_mutex;
    vector<double> sin_coff = coff;

    int mlp_st = 0;
    int sin_st = 0;
    vector<vector<double>> my_qk_share; 
    vector<vector<double>> my_qkv_share; 

    vector<vector<double>> my_v_share;
    vector<vector<double>> my_mlp_share; 
    vector<vector<double>> my_mlp_share_bak; 

    void msg_listener(int fd, string name);
    
public:
    Leecher(int id, int p);
    void connect_all();
    void send_keys();

    void send_input_pool(vector<vector<double>> matrix);
    // void send_qk_pool(vector<vector<double>> matrix);
    // void send_exp_direct_server();
    void send_erf_direct_server();
    void send_gelu_direct_server();

    void send_softmax_direct_server();

    void send_qk_mul_v_direct_server(double div);

    void send_mlp_pool();
    
    void seeder_listener();
    void sever_listener();
    
    void handle_matrix_batch_resp(const PacketHeader& h, const string& body);
    // void handle_qk_batch_resp(const PacketHeader& h, const string& body);



    // void handle_exp_direct_resp(const PacketHeader& h, const string& body);
    void handle_qk_mul_v_direct_resp(const PacketHeader& h, const string& body);

    void handle_div_result(const PacketHeader& h, const std::string& body);
    void handle_erf_result(const PacketHeader& h, const std::string& body);
    void handle_gelu_result(const PacketHeader& h, const std::string& body);
    void handle_softmax_result(const PacketHeader& h, const std::string& body);
    void handle_server_keys(const PacketHeader& h, const std::string& body);
};

#endif
