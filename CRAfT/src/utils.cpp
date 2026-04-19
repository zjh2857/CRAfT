#include "../include/common.h"
#include <fstream>
#include <cmath>

map<int, NodeInfo> g_nodes;
mutex g_nodes_mutex;

SEALContext get_context() {
    EncryptionParameters parms(scheme_type::ckks);
    size_t poly_modulus_degree = 8192;
    parms.set_poly_modulus_degree(poly_modulus_degree);
    parms.set_coeff_modulus(CoeffModulus::Create(poly_modulus_degree, {60 ,60}));

    prng_seed_type fixed_seed;
    for (auto &val : fixed_seed) {
        val = 0x1234567812345678; 
    }
    auto custom_rng_factory = make_shared<Blake2xbPRNGFactory>(fixed_seed);
    parms.set_random_generator(custom_rng_factory);

    return SEALContext(parms);
}



// SEALContext get_context_server() {
//     EncryptionParameters parms(scheme_type::bfv);
//     size_t poly_modulus_degree = 8192;
//     parms.set_poly_modulus_degree(poly_modulus_degree);


//     parms.set_plain_modulus(PlainModulus::Batching(poly_modulus_degree, 59)); 
//     parms.set_coeff_modulus(CoeffModulus::BFVDefault(poly_modulus_degree));
//     cout << parms.plain_modulus().value() << endl;
//     prng_seed_type fixed_seed;
//     for (auto &val : fixed_seed) {
//         val = 0x1234567812345678; 
//     }
//     auto custom_rng_factory = make_shared<Blake2xbPRNGFactory>(fixed_seed);
//     parms.set_random_generator(custom_rng_factory);
    
//     return SEALContext(parms);
// }


SEALContext get_context_alt() {
    // EncryptionParameters parms(scheme_type::ckks);
    // size_t poly_modulus_degree = 8192;
    // parms.set_poly_modulus_degree(poly_modulus_degree);
    // parms.set_coeff_modulus(CoeffModulus::Create(poly_modulus_degree, {60, 40, 40, 60}));

    // // prng_seed_type fixed_seed;
    // // for (auto &val : fixed_seed) {
    // //     val = 0x1234567812345678; 
    // // }
    // // auto custom_rng_factory = make_shared<Blake2xbPRNGFactory>(fixed_seed);
    // // parms.set_random_generator(custom_rng_factory);
    
    // return SEALContext(parms);



    EncryptionParameters parms(scheme_type::bfv);
    size_t poly_modulus_degree = 8192;
    parms.set_poly_modulus_degree(poly_modulus_degree);


    parms.set_plain_modulus(PlainModulus::Batching(poly_modulus_degree, 59)); 
    parms.set_coeff_modulus(CoeffModulus::BFVDefault(poly_modulus_degree));
    cout << parms.plain_modulus().value() << endl;
    prng_seed_type fixed_seed;
    for (auto &val : fixed_seed) {
        val = 0x1234567812345678; 
    }
    auto custom_rng_factory = make_shared<Blake2xbPRNGFactory>(fixed_seed);
    parms.set_random_generator(custom_rng_factory);
    
    return SEALContext(parms);


}



SEALContext get_context_sin() {
    EncryptionParameters parms(scheme_type::bfv);
    size_t poly_modulus_degree = 8192;
    parms.set_poly_modulus_degree(poly_modulus_degree);


    parms.set_plain_modulus(PlainModulus::Batching(poly_modulus_degree, 59)); 
    parms.set_coeff_modulus(CoeffModulus::BFVDefault(poly_modulus_degree));
    cout << parms.plain_modulus().value() << endl;
    prng_seed_type fixed_seed;
    for (auto &val : fixed_seed) {
        val = 0x1234567812345678; 
    }
    auto custom_rng_factory = make_shared<Blake2xbPRNGFactory>(fixed_seed);
    parms.set_random_generator(custom_rng_factory);
    
    return SEALContext(parms);
}
double get_scale() {
    return pow(2.0, 23);
}
double get_scale_alt() {
    return pow(2.0, 23);
    return 302896976.26012814 ;

    // return pow(2.0, 40);
}
double get_scale_sin() {
    return pow(2.0, 23);
    return 302896976.26012814 ;
    // return 100000027647849.27;
}
void load_config(const string& file) {
    ifstream fs(file);
    if (!fs.is_open()) {
        cerr << "Cannot open config file: " << file << endl;
        return;
    }
    
    lock_guard<mutex> lock(g_nodes_mutex);
    int id, role, port;
    string ip;
    while (fs >> id >> role >> ip >> port) {
        g_nodes[id] = {id, role, ip, port};
    }
}

long long get_absolute_microseconds() {
    auto now = std::chrono::steady_clock::now();
    return std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count();
}


const char* get_msg_name(int type) {
    switch(type) {
        case MSG_HELLO:                            return "MSG_HELLO";
        case MSG_KEYS:                             return "MSG_KEYS";
        case MSG_SERVER_KEYS_RESP:                 return "MSG_SERVER_KEYS_RESP";
        case MSG_INPUT_MLP_LEECHER_REQ:            return "MSG_INPUT_MLP_LEECHER_REQ";
        case MSG_MLP_LEECHER_REQ:                  return "MSG_MLP_LEECHER_REQ";
        case MSG_MLP_SEEDER_REQ:                   return "MSG_MLP_SEEDER_REQ";
        case MSG_MLP_SERVER_RESP:                  return "MSG_MLP_SERVER_RESP";
        case MSG_MLP_SEEDER_RESP:                  return "MSG_MLP_SEEDER_RESP";
        case MSG_Q_MUL_K_DIRECT_LEECHER_FINAL_REQ: return "MSG_Q_MUL_K_DIRECT_LEECHER_FINAL_REQ";
        case MSG_ERF_DIRECT_LEECHER_REQ:           return "MSG_ERF_DIRECT_LEECHER_REQ";
        case MSG_ERF_DIRECT_SERVER_RESP:           return "MSG_ERF_DIRECT_SERVER_RESP";
        case MSG_SOFTMAX_DIRECT_LEECHER_REQ:       return "MSG_SOFTMAX_DIRECT_LEECHER_REQ";
        case MSG_SOFTMAX_DIRECT_SERVER_RESP:       return "MSG_SOFTMAX_DIRECT_SERVER_RESP";
        case MSG_QK_MUL_V_DIRECT_LEECHER_REQ:      return "MSG_QK_MUL_V_DIRECT_LEECHER_REQ";
        case MSG_QK_MUL_V_DIRECT_SERVER_RESP:      return "MSG_QK_MUL_V_DIRECT_SERVER_RESP";
        case MSG_QKV_DIRECT_LEECHER_FINAL_REQ:     return "MSG_QKV_DIRECT_LEECHER_FINAL_REQ";
        case MSG_DIRECT_SEEDER_REQ:                return "MSG_DIRECT_SEEDER_REQ";
        case MSG_DIRECT_SEEDER_RESP:               return "MSG_DIRECT_SEEDER_RESP";
        case MSG_GELU_DIRECT_LEECHER_REQ:          return "MSG_GELU_DIRECT_LEECHER_REQ";
        case MSG_GELU_DIRECT_SERVER_RESP:          return "MSG_GELU_DIRECT_SERVER_RESP";
        default:                                   return "UNKNOWN_MSG";
    }
}


