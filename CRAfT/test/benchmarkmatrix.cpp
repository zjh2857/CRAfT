#include <seal/seal.h>
#include <iostream>
#include <vector>
#include <chrono>
#include <omp.h>
#include <sstream>

using namespace std;
using namespace std::chrono;
using namespace seal;

// ============================================
//          
// ============================================
const int TOKENSIZE = 128;      // seq_len (M, K)
const int HEAD = 12;            // num_heads (P)
const int outer_loop_size = 64; // head_dim (N)
const int EMBEDDINGSIZE = outer_loop_size * HEAD; // 64 * 12 = 768

const int VALID_SLOTS_PER_VECTOR = TOKENSIZE * HEAD; // 1536
const int BLOCK_SIZE = 2048; // BFV       
const int CHUNKS_PER_CT = 4; // 8192 / 2048 = 4

vector<vector<uint64_t>> server_share_v_plain(outer_loop_size, vector<uint64_t>(TOKENSIZE * HEAD, 0));

void construct_mock_data() {
    for (int i = 0; i < outer_loop_size; i++) {
        for(int k = 0; k < TOKENSIZE * HEAD; k++) {
            server_share_v_plain[i][k] = (i * 3 + k * 7) % 50 + 1; 
        }
    }
}

// ============================================
//   1     (      )
// ============================================
vector<Ciphertext> run_original_benchmark(shared_ptr<SEALContext> context, PublicKey public_key, BatchEncoder& encoder, Evaluator& evaluator) {
    cout << "\n=============================================" << endl;
    cout << "[  1]      (  : 128x64=8192         )" << endl;
    Encryptor encryptor(*context, public_key);
    vector<Ciphertext> numerators(TOKENSIZE);
    
    for (int j = 0; j < TOKENSIZE; j++) {
        vector<uint64_t> tmp_mock(encoder.slot_count(), 0ULL); 
        for(int k = 0; k < VALID_SLOTS_PER_VECTOR; k++) tmp_mock[k] = (j * 13 + k) % 20 + 1;
        Plaintext pt; encoder.encode(tmp_mock, pt); encryptor.encrypt(pt, numerators[j]);
    }

    auto start_math = high_resolution_clock::now();
    vector<Ciphertext> send_to_client_ciphers(outer_loop_size);

    #pragma omp parallel for
    for(int i = 0; i < outer_loop_size; i++){
        vector<Ciphertext> sum_ciphers(TOKENSIZE);
        for(int j = 0; j < TOKENSIZE; j++){
            vector<uint64_t> tmp; tmp.reserve(TOKENSIZE * HEAD); 
            for(int k = 0; k < TOKENSIZE * HEAD; k++){
                tmp.push_back(server_share_v_plain[i][k / TOKENSIZE * TOKENSIZE + j]);
            }
            Plaintext plain; encoder.encode(tmp, plain); 
            Ciphertext cipher; evaluator.multiply_plain(numerators[j], plain, cipher);
            sum_ciphers[j] = cipher;
        }
        Ciphertext sumup; evaluator.add_many(sum_ciphers, sumup);
        send_to_client_ciphers[i] = sumup;
    }
    cout << "  ->   : " << duration_cast<milliseconds>(high_resolution_clock::now() - start_math).count() << " ms" << endl;
    return send_to_client_ciphers;
}

// ============================================
//   2      (       )
// ============================================
vector<Ciphertext> run_opt_pc_benchmark(shared_ptr<SEALContext> context, PublicKey public_key, GaloisKeys& galois_keys, BatchEncoder& encoder, Evaluator& evaluator) {
    cout << "\n=============================================" << endl;
    cout << "[  2]        (  : 32x64=2048           )" << endl;
    Encryptor encryptor(*context, public_key);
    int packed_ct_size = TOKENSIZE / CHUNKS_PER_CT; 
    vector<Ciphertext> packed_numerators(packed_ct_size);
    
    for (int j_pack = 0; j_pack < packed_ct_size; j_pack++) {
        vector<uint64_t> tmp_mock(encoder.slot_count(), 0ULL); 
        for(int c = 0; c < CHUNKS_PER_CT; c++) {
            int j_real = j_pack * CHUNKS_PER_CT + c;
            for(int k = 0; k < VALID_SLOTS_PER_VECTOR; k++) tmp_mock[c * BLOCK_SIZE + k] = (j_real * 13 + k) % 20 + 1; 
        }
        Plaintext pt; encoder.encode(tmp_mock, pt); encryptor.encrypt(pt, packed_numerators[j_pack]);
    }

    auto start_math = high_resolution_clock::now();
    vector<Ciphertext> send_to_client_ciphers(outer_loop_size);

    #pragma omp parallel for
    for(int i = 0; i < outer_loop_size; i++){
        vector<Ciphertext> sum_ciphers(packed_ct_size); 
        for(int j_pack = 0; j_pack < packed_ct_size; j_pack++){
            vector<uint64_t> tmp(encoder.slot_count(), 0ULL); 
            for(int c = 0; c < CHUNKS_PER_CT; c++) {
                int j_real = j_pack * CHUNKS_PER_CT + c;
                for(int k = 0; k < TOKENSIZE * HEAD; k++) tmp[c * BLOCK_SIZE + k] = server_share_v_plain[i][k / TOKENSIZE * TOKENSIZE + j_real];
            }
            Plaintext plain; encoder.encode(tmp, plain); 
            Ciphertext cipher; evaluator.multiply_plain(packed_numerators[j_pack], plain, cipher);
            sum_ciphers[j_pack] = cipher;
        }
        Ciphertext sumup; evaluator.add_many(sum_ciphers, sumup);
        
        Ciphertext rotated;
        evaluator.rotate_rows(sumup, 2048, galois_keys, rotated); evaluator.add_inplace(sumup, rotated);
        evaluator.rotate_columns(sumup, galois_keys, rotated); evaluator.add_inplace(sumup, rotated);
        send_to_client_ciphers[i] = sumup;
    }
    cout << "  ->   : " << duration_cast<milliseconds>(high_resolution_clock::now() - start_math).count() << " ms" << endl;
    return send_to_client_ciphers;
}

// ============================================
//   3        (     +          +    )
// ============================================
vector<Ciphertext> run_opt_cc_benchmark(shared_ptr<SEALContext> context, PublicKey public_key, GaloisKeys& g_keys, RelinKeys& r_keys, BatchEncoder& encoder, Evaluator& evaluator) {
    cout << "\n=============================================" << endl;
    cout << "[  3]           (  -           )" << endl;
    
    Encryptor encryptor(*context, public_key);
    int packed_ct_size = TOKENSIZE / CHUNKS_PER_CT; 
    
    // (Offline    ):                  Ciphertext!
    vector<Ciphertext> left_ciphers(packed_ct_size);
    for (int j_pack = 0; j_pack < packed_ct_size; j_pack++) {
        vector<uint64_t> tmp_mock(encoder.slot_count(), 0ULL); 
        for(int c = 0; c < CHUNKS_PER_CT; c++) {
            int j_real = j_pack * CHUNKS_PER_CT + c;
            for(int k=0; k<VALID_SLOTS_PER_VECTOR; k++) tmp_mock[c*BLOCK_SIZE + k] = (j_real * 13 + k) % 20 + 1; 
        }
        Plaintext pt; encoder.encode(tmp_mock, pt); encryptor.encrypt(pt, left_ciphers[j_pack]);
    }

    //     server_share          
    vector<vector<Ciphertext>> right_ciphers(outer_loop_size, vector<Ciphertext>(packed_ct_size));
    for(int i = 0; i < outer_loop_size; i++){
        for(int j_pack = 0; j_pack < packed_ct_size; j_pack++){
            vector<uint64_t> tmp(encoder.slot_count(), 0ULL); 
            for(int c = 0; c < CHUNKS_PER_CT; c++) {
                int j_real = j_pack * CHUNKS_PER_CT + c;
                for(int k=0; k<TOKENSIZE*HEAD; k++) tmp[c*BLOCK_SIZE + k] = server_share_v_plain[i][k/TOKENSIZE*TOKENSIZE + j_real];
            }
            Plaintext pt; encoder.encode(tmp, pt); encryptor.encrypt(pt, right_ciphers[i][j_pack]);
        }
    }

    auto start_math = high_resolution_clock::now();
    vector<Ciphertext> send_to_client_ciphers(outer_loop_size);

    #pragma omp parallel for
    for(int i = 0; i < outer_loop_size; i++){
        vector<Ciphertext> sum_ciphers(packed_ct_size); 
        
        for(int j_pack = 0; j_pack < packed_ct_size; j_pack++){
            Ciphertext cipher;
            // !!!       !!!        size = 3                  
            evaluator.multiply(left_ciphers[j_pack], right_ciphers[i][j_pack], cipher);
            sum_ciphers[j_pack] = cipher;
        }

        Ciphertext sumup;
        // !!! add_many        size = 3    
        evaluator.add_many(sum_ciphers, sumup);

        //        SEAL            size=2,              , 
        //                                   Relinearize 
        evaluator.relinearize_inplace(sumup, r_keys); 

        Ciphertext rotated;
        evaluator.rotate_rows(sumup, 2048, g_keys, rotated); 
        evaluator.add_inplace(sumup, rotated);
        evaluator.rotate_columns(sumup, g_keys, rotated); 
        evaluator.add_inplace(sumup, rotated);
        
        send_to_client_ciphers[i] = sumup;
    }
    cout << "  ->   : " << duration_cast<milliseconds>(high_resolution_clock::now() - start_math).count() << " ms" << endl;
    return send_to_client_ciphers;
}

// ============================================
//      (      )
// ============================================
void verify_correctness(shared_ptr<SEALContext> context, SecretKey secret_key, BatchEncoder& encoder, 
                        const vector<Ciphertext>& r_orig, const vector<Ciphertext>& r_opt_pc, const vector<Ciphertext>& r_opt_cc) {
    cout << "\n=============================================" << endl;
    cout << "[  4]        " << endl;
    
    Decryptor decryptor(*context, secret_key);
    bool all_match = true;

    for (int i = 0; i < outer_loop_size; i++) {
        Plaintext pt_orig, pt_opt_pc, pt_opt_cc;
        decryptor.decrypt(r_orig[i], pt_orig);
        decryptor.decrypt(r_opt_pc[i], pt_opt_pc);
        decryptor.decrypt(r_opt_cc[i], pt_opt_cc); // SEAL        size   (  Size 2 3)     

        vector<uint64_t> vec_orig, vec_opt_pc, vec_opt_cc;
        encoder.decode(pt_orig, vec_orig);
        encoder.decode(pt_opt_pc, vec_opt_pc);
        encoder.decode(pt_opt_cc, vec_opt_cc);

        for (int k = 0; k < VALID_SLOTS_PER_VECTOR; k++) {
            if (vec_orig[k] != vec_opt_pc[k] || vec_orig[k] != vec_opt_cc[k]) {
                cout << "  ❌        i=" << i << ",    k=" << k << endl;
                cout << "    [1]  : " << vec_orig[k] << " | [2]  2: " << vec_opt_pc[k] << " | [3]  3: " << vec_opt_cc[k] << endl;
                all_match = false; break;
            }
        }
        if(!all_match) break;
    }
    if (all_match) cout << "  ✅            1536                " << endl;
    cout << "=============================================\n" << endl;
}


int main() {
    EncryptionParameters parms(scheme_type::bfv);
    size_t poly_modulus_degree = 8192;
    parms.set_poly_modulus_degree(poly_modulus_degree);
    parms.set_coeff_modulus(CoeffModulus::BFVDefault(poly_modulus_degree));
    //    20 bits              (        )
    parms.set_plain_modulus(PlainModulus::Batching(poly_modulus_degree, 20));
    auto context = make_shared<SEALContext>(parms);

    KeyGenerator keygen(*context);
    SecretKey secret_key = keygen.secret_key();
    PublicKey public_key; keygen.create_public_key(public_key);
    
    GaloisKeys galois_keys; keygen.create_galois_keys(galois_keys);
    RelinKeys relin_keys;   keygen.create_relin_keys(relin_keys); //   3       

    BatchEncoder encoder(*context); Evaluator evaluator(*context);
    omp_set_num_threads(omp_get_max_threads()); 
    cout << "   OMP        : " << omp_get_max_threads() << endl;

    construct_mock_data();

    //              
    auto res_orig = run_original_benchmark(context, public_key, encoder, evaluator);
    auto res_opt_pc = run_opt_pc_benchmark(context, public_key, galois_keys, encoder, evaluator);
    auto res_opt_cc = run_opt_cc_benchmark(context, public_key, galois_keys, relin_keys, encoder, evaluator);

    //     
    verify_correctness(context, secret_key, encoder, res_orig, res_opt_pc, res_opt_cc);

    return 0;
}