#include "seal/seal.h"
#include <iostream>
#include <vector>
#include <random>
#include <string>

using namespace seal;
using namespace std;

struct TestConfig {
    size_t poly_degree = 4096;
    int plain_modulus_bits = 50;
    int msg_bits = 15;
    int multiplier_bits = 15;
    int q_start = 150;
    int q_end = 60;
};

void print_usage() {
    cout << "  : ./SealTest ... (    )\n";
}

vector<int> get_exact_q_sizes(int target_q_bits) {
    vector<int> bit_sizes;
    int remaining = target_q_bits;
    while (remaining > 0) {
        if (remaining > 60) {
            bit_sizes.push_back(60);
            remaining -= 60;
        } else {
            bit_sizes.push_back(remaining);
            remaining = 0;
        }
    }
    bit_sizes.push_back(60); //     P
    return bit_sizes;
}

//    : 1 (  ), 0 (      ), -1 (   SEAL       )
int test_bfv_random(int target_q_bits, const TestConfig& cfg, int& out_actual_q) {
    EncryptionParameters parms(scheme_type::bfv);
    parms.set_poly_modulus_degree(cfg.poly_degree);
    parms.set_plain_modulus(CoeffModulus::Create(cfg.poly_degree, {cfg.plain_modulus_bits})[0]);

    try {
        parms.set_coeff_modulus(CoeffModulus::Create(cfg.poly_degree, get_exact_q_sizes(target_q_bits)));
    } catch (...) {
        return -1; //         
    }

    SEALContext context(parms, true, sec_level_type::none);
    if (!context.parameters_set()) return -1; //     (t q   )    

    out_actual_q = context.first_context_data()->total_coeff_modulus_bit_count();

    KeyGenerator keygen(context);
    SecretKey secret_key = keygen.secret_key();
    PublicKey public_key;
    keygen.create_public_key(public_key);

    Encryptor encryptor(context, public_key);
    Evaluator evaluator(context);
    Decryptor decryptor(context, secret_key);
    BatchEncoder batch_encoder(context);
    size_t slot_count = batch_encoder.slot_count();
    uint64_t plain_modulus_val = parms.plain_modulus().value();

    random_device rd;
    mt19937_64 gen(rd());
    uint64_t max_msg = (cfg.msg_bits >= 64) ? ~0ULL : (1ULL << cfg.msg_bits) - 1;
    uint64_t max_multiplier = (cfg.multiplier_bits >= 64) ? ~0ULL : (1ULL << cfg.multiplier_bits) - 1;

    uniform_int_distribution<uint64_t> dist_msg(0, max_msg);
    uniform_int_distribution<uint64_t> dist_mul(0, max_multiplier);

    vector<uint64_t> pod_matrix(slot_count);
    vector<uint64_t> pod_multiplier(slot_count);
    vector<uint64_t> expected(slot_count);

    for (size_t i = 0; i < slot_count; i++) {
        pod_matrix[i] = dist_msg(gen);
        pod_multiplier[i] = dist_mul(gen);
        unsigned __int128 raw_expected = (unsigned __int128)pod_matrix[i] * pod_multiplier[i];
        expected[i] = (uint64_t)(raw_expected % plain_modulus_val);
    }

    Plaintext pt_msg, pt_multiplier;
    batch_encoder.encode(pod_matrix, pt_msg);
    batch_encoder.encode(pod_multiplier, pt_multiplier);

    Ciphertext ct;
    encryptor.encrypt(pt_msg, ct);
    evaluator.multiply_plain_inplace(ct, pt_multiplier);

    int budget = decryptor.invariant_noise_budget(ct);

    Plaintext pt_result;
    decryptor.decrypt(ct, pt_result);
    vector<uint64_t> result;
    batch_encoder.decode(pt_result, result);

    bool all_correct = true;
    for (size_t i = 0; i < slot_count; i++) {
        if (result[i] != expected[i]) {
            all_correct = false;
            break; 
        }
    }

    if (all_correct) {
        cout << "[OK]   q: " << target_q_bits 
             << " |   q: " << out_actual_q 
             << " |    |     : " << budget << " bits" << endl;
        return 1;
    } else {
        cout << "[FAIL]   q: " << target_q_bits 
             << " |   q: " << out_actual_q 
             << " |             " << endl;
        return 0;
    }
}

TestConfig parse_args(int argc, char** argv) {
    TestConfig cfg;
    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "-N" && i + 1 < argc) cfg.poly_degree = stoull(argv[++i]);
        else if (arg == "-t" && i + 1 < argc) cfg.plain_modulus_bits = stoi(argv[++i]);
        else if (arg == "-m" && i + 1 < argc) cfg.msg_bits = stoi(argv[++i]);
        else if (arg == "-c" && i + 1 < argc) cfg.multiplier_bits = stoi(argv[++i]);
        else if (arg == "-qs" && i + 1 < argc) cfg.q_start = stoi(argv[++i]);
        else if (arg == "-qe" && i + 1 < argc) cfg.q_end = stoi(argv[++i]);
    }
    return cfg;
}

int main(int argc, char** argv) {
    TestConfig cfg = parse_args(argc, argv);
    cout << "========================================================\n";
    cout << " SEAL BFV (       ) N:" << cfg.poly_degree 
         << " t:" << cfg.plain_modulus_bits << "bit \n"
         << " Range: " << cfg.q_start << " to " << cfg.q_end << "\n";
    cout << "========================================================\n";

    for (int q_bits = cfg.q_start; q_bits >= cfg.q_end; q_bits -= 1) {
        int actual_q = 0;
        int status = test_bfv_random(q_bits, cfg, actual_q);
        
        if (status == -1) {
            //        SEAL                
            cout << "[  ]   q: " << q_bits << " | SEAL                 " << endl;
            continue;
        } else if (status == 0) {
            //             
            cout << "\n>>>                     q   : " << q_bits + 1 << " bits <<<\n" << endl;
            break;
        }
    }

    return 0;
}