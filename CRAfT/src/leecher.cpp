#include "../include/p2p.h"
#include <unistd.h>
#include <sstream>
#include <sys/socket.h>
#include "seal/util/ntt.h" 
#include "seal/util/polyarithsmallmod.h"
#include <cassert>

using namespace std;
Leecher::Leecher(int id, int p) : my_id(id), port(p), context(get_context()), 
                                  context_alt(get_context_alt()),
                                  context_sin(get_context_sin()),
                                  server_socket(-1), seeder_socket(-1), evaluator_sin(context_sin), evaluator_alt(context_alt)
                                  {






    keygen = make_shared<KeyGenerator>(context);
    sk = keygen->secret_key();
    
    



    // keygen->create_public_key(pk);
    keygen->create_relin_keys(rlk);
    encryptor = make_shared<Encryptor>(context, sk);
    decryptor = make_shared<Decryptor>(context, sk);
    encoder = make_shared<CKKSEncoder>(context);
    evaluator = make_shared<Evaluator>(context);


    keygen_alt = make_shared<KeyGenerator>(context_alt);
    sk_alt = keygen_alt->secret_key();
    // keygen_alt->create_public_key(pk_alt);
    keygen_alt->create_relin_keys(rlk_alt);
    keygen_alt->create_galois_keys(glk_alt); // <-- [  ]           

    encryptor_alt = make_shared<Encryptor>(context_alt, sk_alt);
    decryptor_alt = make_shared<Decryptor>(context_alt, sk_alt);
    encoder_alt = make_shared<BatchEncoder>(context_alt);


    keygen_sin = make_shared<KeyGenerator>(context_sin);
    sk_sin = keygen_sin->secret_key();
    keygen_sin->create_relin_keys(rlk_sin);
    encryptor_sin = make_shared<Encryptor>(context_sin, sk_sin);
    decryptor_sin = make_shared<Decryptor>(context_sin, sk_sin);
    encoder_sin = make_shared<BatchEncoder>(context_sin);
}


void Leecher::connect_all() {
    {
        lock_guard<mutex> lock(g_nodes_mutex);
        for (auto& kv : g_nodes) {
            if (kv.second.role == 0 && server_socket < 0) {
                while (server_socket < 0) {
                    server_socket = connect_to(kv.second.ip, kv.second.port);
                    if (server_socket < 0) sleep(1);
                }
                send_packet(server_socket, MSG_HELLO, my_id, "");
            }
            else if (kv.second.role == 1 && seeder_socket < 0) {
                while (seeder_socket < 0) {
                    seeder_socket = connect_to(kv.second.ip, kv.second.port);
                    if (seeder_socket < 0) sleep(1);
                }
                send_packet(seeder_socket, MSG_HELLO, my_id, "");
            }
        }
    }
    cout << "Leecher " << my_id << " connected to server and seeder" << endl;
}


// void Leecher::seeder_listener() {

//     int fd = seeder_socket;
//     PacketHeader h = recv_header(fd);
//     long long st = get_absolute_microseconds();
//     string body = recv_body(fd, h.size);
//     long long ed = get_absolute_microseconds();
//     lanData += h.size;
//     cout <<"[MSG] " << get_msg_name(h.type) << "[LAN] " << h.size << " speed" << 1.0*h.size / (ed-st)<< endl;

//     if (h.type == MSG_MLP_SEEDER_RESP) {



        
//         handle_matrix_batch_resp(h,body);
//     }
//     body.clear();
//     body.shrink_to_fit();
//     // if (h.type == MSG_QK_POOL_RESULT) {
//     //     handle_qk_batch_resp(h,body);
//     // }
// }

void Leecher::seeder_listener() {
    int fd = seeder_socket;
    PacketHeader h = recv_header(fd);

    if (h.type == MSG_MLP_SEEDER_RESP) {
        FileLock lock("/tmp/global_sync.lock");

        long long st = get_absolute_microseconds();
        std::cout << __FILE__ << ":" << __LINE__ << std::endl;
        
        string body = recv_body(fd, h.size);
        std::cout << __FILE__ << ":" << __LINE__ << std::endl;
        
        long long ed = get_absolute_microseconds();
        lanData += h.size;
        cout <<"[MSG] " << get_msg_name(h.type) << "[LAN] " << h.size << " speed" << 1.0*h.size / (ed-st)<< endl;

        handle_matrix_batch_resp(h, body);

        body.clear();
        body.shrink_to_fit();
        
    } 

}
void Leecher::handle_matrix_batch_resp(const PacketHeader& h, const string& body) {
    stringstream ss(body);
    int total_count;
    ss.read((char*)&total_count, sizeof(int));


    if(this->mlp_st == 2 || this->mlp_st == 4){
        vector<vector<double>> matrix;
        matrix.resize(EMBEDDINGSIZE);
        for (int i = 0; i < EMBEDDINGSIZE; ++i) {
            Ciphertext cipher;
            Plaintext p;
            vector<double> vec;
            cipher.load(context,ss);
            decryptor->decrypt(cipher, p);
            encoder->decode_coff(p, vec);
            for(int j = my_id * TOKENSIZE; j < my_id * TOKENSIZE + TOKENSIZE; j++){
                matrix[i].push_back(vec[j]);
            }
        }
        if(PRINTTENSOR)cout << "mlp " << mlp_st << endl;

        if(PRINTTENSOR)print(matrix);
        my_mlp_share = matrix;
        return ;
    }


    if(this->mlp_st == 3){
        vector<vector<double>> matrix;
        matrix.resize(4 * EMBEDDINGSIZE);
        for (int i = 0; i < 4 * EMBEDDINGSIZE; ++i) {
            Ciphertext cipher;
            Plaintext p;
            vector<double> vec;
            cipher.load(context,ss);
            decryptor->decrypt(cipher, p);
            encoder->decode_coff(p, vec);
            for(int j = my_id * TOKENSIZE; j < my_id * TOKENSIZE + TOKENSIZE; j++){
                matrix[i].push_back(vec[j]);
            }
        }
        if(PRINTTENSOR)cout << "mlp " << mlp_st << endl;
        if(PRINTTENSOR)print(matrix);
        my_mlp_share = matrix;
        return ;
    }


    vector<Ciphertext> ct_q_shares(EMBEDDINGSIZE);
    vector<Ciphertext> ct_k_shares(EMBEDDINGSIZE);
    vector<Ciphertext> ct_v_shares(EMBEDDINGSIZE);
    vector<Ciphertext> ct_qk_share;
    for (int i = 0; i < EMBEDDINGSIZE; ++i) ct_q_shares[i].load(context, ss);
    for (int i = 0; i < EMBEDDINGSIZE; ++i) ct_k_shares[i].load(context, ss);
    for (int i = 0; i < EMBEDDINGSIZE; ++i) ct_v_shares[i].load(context, ss);
    for (int i = 0; i < total_count - 3 * EMBEDDINGSIZE; ++i){
        Ciphertext cipher;
        cipher.load(context_sin, ss);
        if(i >= (my_id - STARTID) * (EMBEDDINGSIZE / HEAD) && i < (my_id - STARTID + 1) * (EMBEDDINGSIZE / HEAD)){
            ct_qk_share.push_back(cipher);
        }
    }     

    
    vector<vector<double>> q_prime_mat(EMBEDDINGSIZE);
    vector<vector<double>> k_prime_mat(EMBEDDINGSIZE);
    vector<vector<double>> v_prime_mat(EMBEDDINGSIZE);
    vector<vector<double>> correction_mat(TOKENSIZE);
    for (int i = 0; i < EMBEDDINGSIZE; ++i) {
        Plaintext p;
        decryptor->decrypt(ct_q_shares[i], p);
        encoder->decode_coff(p, q_prime_mat[i]);
        decryptor->decrypt(ct_k_shares[i], p);
        encoder->decode_coff(p, k_prime_mat[i]);
        decryptor->decrypt(ct_v_shares[i], p);
        encoder->decode_coff(p, v_prime_mat[i]);
    }



    

    this->my_qk_share.clear();
    this->my_qk_share.resize(TOKENSIZE);
    for (int j = 0; j < TOKENSIZE; ++j) {
        vector<double> current_col(TOKENSIZE * HEAD, 0);
        for (int i = 0; i < EMBEDDINGSIZE; ++i) {
            double k_val = k_prime_mat[i][j + my_id * TOKENSIZE];
            
            const vector<double>& q_vec = q_prime_mat[i];
            for (int k = 0; k < TOKENSIZE; ++k) {
                current_col[k + i / (EMBEDDINGSIZE / HEAD) * TOKENSIZE] += q_vec[k + my_id * TOKENSIZE] * k_val ;
            }
        }
        this->my_qk_share[j] = current_col;
    }
    this->my_v_share.clear();
    this->my_v_share.resize(EMBEDDINGSIZE/HEAD);
    // for(int i=0; i<EMBEDDINGSIZE ; ++i) {
    //     vector<double> v_row(TOKENSIZE);
    //     std::copy_n(v_prime_mat[i].begin()+my_id * TOKENSIZE, TOKENSIZE, v_row.begin());
    //     this->my_v_share[i] = v_row;
    // }


    for(int i = 0; i < EMBEDDINGSIZE/HEAD; i++){
        vector<double> v_row(TOKENSIZE * HEAD);
        for(int j = 0; j < TOKENSIZE * HEAD; j++){
            v_row[j] = v_prime_mat[(j / TOKENSIZE) * (EMBEDDINGSIZE / HEAD) + i][my_id * TOKENSIZE +  j % TOKENSIZE];
        }
        my_v_share[i] = v_row;
    }

    if(PRINTTENSOR)cout << "qk share" << endl;
    if(PRINTTENSOR)print(my_qk_share);
    if(PRINTTENSOR)cout << "v share" << endl;
    if(PRINTTENSOR)print(my_v_share);



    vector<vector<int64_t>> s_qk;
    vector<Ciphertext> send_to_server_ciphers;

    const int J_SIZE = EMBEDDINGSIZE / HEAD;
    const int K_SIZE = TOKENSIZE * HEAD;

    // ---- [  ] BFV        ----
    size_t vec_len = 2 * K_SIZE;
    size_t total_slots = encoder_sin->slot_count();
    size_t row_size = total_slots / 2;
    int chunks_per_row = std::max((size_t)1, row_size / vec_len);
    int chunks_per_ct = chunks_per_row * 2;
    int packed_ct_num = (TOKENSIZE + chunks_per_ct - 1) / chunks_per_ct;

    s_qk.resize(TOKENSIZE * J_SIZE); //       s_qk           
    send_to_server_ciphers.resize(packed_ct_num);

    // [   :                                   ]
    #pragma omp parallel for
    for(int p = 0; p < packed_ct_num; p++){
        vector<Ciphertext> sum_ciphers;
        sum_ciphers.reserve(J_SIZE); 

        for(int j = 0; j < J_SIZE; j++){
            vector<int64_t> tmp_packed(total_slots, 0);
            
            //      i (0   TOKENSIZE-1)                   
            for(int c = 0; c < chunks_per_ct; c++){
                int i = p * chunks_per_ct + c;
                if(i < TOKENSIZE){
                    int row = c / chunks_per_row;
                    int col = c % chunks_per_row;
                    int offset = row * row_size + col * vec_len;

                    for(int k = 0; k < K_SIZE; k++){
                        tmp_packed[offset + k] = round(k_prime_mat[j + (k / TOKENSIZE) * J_SIZE][(my_id) * TOKENSIZE + i]);
                    }
                    for(int k = 0; k < K_SIZE; k++){
                        tmp_packed[offset + K_SIZE + k] = round(q_prime_mat[j + (k / TOKENSIZE) * J_SIZE][(my_id) * TOKENSIZE + i]);
                    }
                }
            }
            
            Plaintext plain;
            encoder_sin->encode(tmp_packed, plain);
            
            Ciphertext cipher;
            //                    i          J_SIZE       !
            evaluator_sin.multiply_plain(ct_qk_share[j], plain, cipher);
            
            sum_ciphers.push_back(cipher);
        }

        Ciphertext sumup;
        evaluator_sin.add_many(sum_ciphers, sumup);
        send_to_server_ciphers[p] = sumup;
    }





    stringstream resp;
    //                TOKENSIZE  
    int nums = send_to_server_ciphers.size();
    resp.write((char*)&nums, sizeof(int));

    for(int i = 0; i < nums; i++) send_to_server_ciphers[i].save(resp);
    if (server_socket >= 0) {
        send_packet(server_socket, MSG_Q_MUL_K_DIRECT_LEECHER_FINAL_REQ, my_id, resp.str());
    }
    
}

// void Leecher::handle_qk_batch_resp(const PacketHeader& h, const string& body) {
//     stringstream ss(body);
//     int total_count;
//     ss.read((char*)&total_count, sizeof(int));
//     cout << total_count << endl;

    
//     for(int i = 0; i < total_count; i++){
//         Ciphertext c;
//         Plaintext p;
//         c.load(context,ss);
//         decryptor->decrypt(c, p);
//         vector<complex<double>> tmp;
//         encoder->decode(p, tmp);
//         for(int j = 0; j < 16; j++){
//             cout << tmp[j] << " ";
//         }
//         cout << endl << endl;
//     }
// }

void Leecher::sever_listener() {
    int fd = server_socket;

    PacketHeader h = recv_header(fd);




    long long st = get_absolute_microseconds();
    string body = recv_body(fd, h.size);
    long long ed = get_absolute_microseconds();
    lanData += h.size;
    cout <<"[MSG] " << get_msg_name(h.type) << "[WAN] " << h.size << " speed" << 1.0 * h.size / (ed-st)<< endl;

    switch(h.type) {
        // case MSG_EXP_DIRECT_SERVER_RESP: 
            // handle_exp_direct_resp(h,body); break;
        case MSG_QK_MUL_V_DIRECT_SERVER_RESP: 
            handle_qk_mul_v_direct_resp(h, body); break;
        case MSG_ERF_DIRECT_SERVER_RESP: 
            handle_erf_result(h, body); break;
        case MSG_GELU_DIRECT_SERVER_RESP: 
            handle_gelu_result(h, body); break;
        case MSG_SOFTMAX_DIRECT_SERVER_RESP: 
            handle_softmax_result(h, body); break;
        case MSG_SERVER_KEYS_RESP: 
            handle_server_keys(h, body); 
            break;
    }
}

void Leecher::handle_server_keys(const PacketHeader& h, const string& body) {
    stringstream ss(body);
    try {
        server_rlk_alt.load(context_alt, ss);
        server_glk_alt.load(context_alt, ss); // <-- [       Galois   ]
        cout << "Leecher " << my_id << ": Successfully loaded Server's rlk and glk." << endl;
    } catch (...) {
        cerr << "Leecher " << my_id << ": Failed to load keys from Server!" << endl;
    }
}
// void Leecher::handle_exp_direct_resp(const PacketHeader& h, const string& body) {
//     stringstream ss(body);
//     int num_ciphertexts = 0;
//     ss.read(reinterpret_cast<char*>(&num_ciphertexts), sizeof(num_ciphertexts));

//     vector<double> all_flattened_results;

//     for (int k = 0; k < num_ciphertexts; ++k) {
//         Ciphertext res;
//         res.load(context_alt, ss);

//         Plaintext plain;
//         decryptor_alt->decrypt(res, plain);

//         vector<double> part_vec;
//         encoder_alt->decode(plain, part_vec);


//         all_flattened_results.insert(all_flattened_results.end(), part_vec.begin(), part_vec.end());
//     }

//     size_t rows = my_qk_share.size();
//     if (rows == 0) {
//         cerr << "Error: my_qk_share is empty, cannot reshape result." << endl;
//         return;
//     }
//     size_t cols = my_qk_share[0].size();

//     size_t global_idx = 0; 

//     for (size_t i = 0; i < rows; ++i) {
//         for (size_t j = 0; j < cols; ++j) {
//             if (global_idx < all_flattened_results.size()) {
//                 my_qk_share[i][j] = all_flattened_results[global_idx];
//                 global_idx++;
//             } else {
//                 cerr << "Warning: Result vector is shorter than matrix size!" << endl;
//             }
//         }
//     }

//     // if (!my_qk_share.empty() && !my_qk_share[0].empty()) {
//     //     cout << "Leecher " << my_id << ": [Server] DIRECT Result Decrypted." << endl;
//     //     cout << "First Element (my_qk_share[0][0]): " << my_qk_share[0][0] << endl;
//     // }
//     if(PRINTTENSOR)cout << "qk share exp" << endl;
//     if(PRINTTENSOR)print(my_qk_share);
// }



void Leecher::handle_qk_mul_v_direct_resp(const PacketHeader& h, const string& body) {
    stringstream ss(body);
    int total_count;
    ss.read((char*)&total_count, sizeof(int));
    
    // ---- [  ] BFV        ----
    size_t vec_len = TOKENSIZE * HEAD;
    size_t total_slots = encoder_alt->slot_count();
    size_t row_size = total_slots / 2;
    int chunks_per_row = std::max((size_t)1, row_size / vec_len);
    int chunks_per_ct = chunks_per_row * 2;
    int packed_ct_num = (TOKENSIZE + chunks_per_ct - 1) / chunks_per_ct;

    vector<Ciphertext> ct_qk_shares_server(packed_ct_num);
    vector<Ciphertext> ct_qk_shares_client(packed_ct_num);
    vector<Ciphertext> ct_mask_qkv_shares(EMBEDDINGSIZE / HEAD);

    std::cout << __FILE__ << ":" << __LINE__ << "\tTIME:"<<get_absolute_microseconds() << std::endl;

    for (int p = 0; p < packed_ct_num; ++p) ct_qk_shares_server[p].load(context_alt, ss);
    for (int p = 0; p < packed_ct_num; ++p) ct_qk_shares_client[p].load(context_alt, ss);
    for (int i = 0; i < EMBEDDINGSIZE / HEAD; ++i) ct_mask_qkv_shares[i].load(context_alt, ss);

    std::cout << __FILE__ << ":" << __LINE__ << "\tTIME:"<<get_absolute_microseconds() << std::endl;

    // ---- [     BFV     ] ----
    for(int p = 0; p < packed_ct_num; p++){ 
        Plaintext plain;
        decryptor_alt->decrypt(ct_qk_shares_client[p], plain);
        vector<double> dec_vec;
        encoder_alt->decode(plain, dec_vec, get_scale_alt());
        
        for (int c = 0; c < chunks_per_ct; ++c) {
            int original_idx = p * chunks_per_ct + c;
            if (original_idx < my_qk_share.size()) {
                int row = c / chunks_per_row;
                int col = c % chunks_per_row;
                int offset = row * row_size + col * vec_len;
                //                 
                vector<double> sliced(dec_vec.begin() + offset, dec_vec.begin() + offset + vec_len);
                my_qk_share[original_idx] = sliced;
            }
        }
    }
    
    std::cout << __FILE__ << ":" << __LINE__ << "\tTIME:"<<get_absolute_microseconds() << std::endl;

    this->my_qkv_share.clear();
    this->my_qkv_share.resize(EMBEDDINGSIZE / HEAD);

    // [          0          ]
    for(int i = 0; i < my_qkv_share.size(); i++){ 
        Plaintext plain;
        decryptor_alt->decrypt(ct_mask_qkv_shares[i], plain);
        vector<double> part_vec;
        encoder_alt->decode(plain, part_vec, get_scale_alt() );
        part_vec.resize(TOKENSIZE * HEAD);
        my_qkv_share[i] = part_vec;
    }

    // [                        ]
    for(int i = 0; i < HEAD; i++){
        for(int j = 0; j < EMBEDDINGSIZE / HEAD; j++){
            for(int k = 0; k < TOKENSIZE; k++){
                for(int m = 0; m < TOKENSIZE; m++){
                    double x = my_qk_share[m][i * TOKENSIZE + k];
                    double y = my_v_share[j][i * TOKENSIZE + m];
                    my_qkv_share[j][i * TOKENSIZE + k] += x * y;
                }
            }
        }
    }

    const int I_SIZE = EMBEDDINGSIZE / HEAD;
    vector<Ciphertext> send_to_server_ciphers(I_SIZE);

    #pragma omp parallel for
    for(int i = 0; i < I_SIZE; i++){
        vector<Ciphertext> sum_ciphers(packed_ct_num);
        
        for(int p = 0; p < packed_ct_num; p++){
            vector<double> tmp(total_slots, 0.0);
            
            for(int c = 0; c < chunks_per_ct; ++c){
                int j = p * chunks_per_ct + c;
                if(j < TOKENSIZE) {
                    int row = c / chunks_per_row;
                    int col = c % chunks_per_row;
                    int offset = row * row_size + col * vec_len;

                    for(int k = 0; k < vec_len; k++){
                        double x = my_v_share[i][(k / TOKENSIZE) * TOKENSIZE + j];
                        tmp[offset + k] = x;
                    }
                }
            }
            
            parms_id_type target_parms_id = ct_qk_shares_server[p].parms_id();
            Plaintext plain;
            encoder_alt->encode(tmp, target_parms_id, get_scale_alt(), plain);
            
            Ciphertext cipher;
            evaluator_alt.multiply_plain(ct_qk_shares_server[p], plain, cipher);
            sum_ciphers[p] = cipher;
        }
        
        Ciphertext sumup;
        evaluator_alt.add_many(sum_ciphers, sumup);
        
        Ciphertext final_sum = sumup;
        //        "             "
        int actual_valid_chunks = std::min((int)TOKENSIZE, chunks_per_ct);
        int used_cols = std::min(actual_valid_chunks, chunks_per_row);
        // 1.                             
        if (actual_valid_chunks > chunks_per_row) {
            Ciphertext rotated_cols;
            evaluator_alt.rotate_columns(sumup, server_glk_alt, rotated_cols);
            evaluator_alt.add_inplace(final_sum, rotated_cols);
        }
        // 2.                      8     3     
        int step = 1;
        while (step < used_cols) {
            Ciphertext rotated_rows;
            evaluator_alt.rotate_rows(final_sum, step * vec_len, server_glk_alt, rotated_rows);
            evaluator_alt.add_inplace(final_sum, rotated_rows);
            step *= 2; //     1, 2, 4, 8      
        }
        
        send_to_server_ciphers[i] = final_sum; 
        // ==============================================================
    }

    std::cout << __FILE__ << ":" << __LINE__ << "\tTIME:"<<get_absolute_microseconds() << std::endl;
    stringstream resp;
    int nums = send_to_server_ciphers.size();
    resp.write((char*)&nums, sizeof(int));
    for(int i = 0; i < nums; i++) send_to_server_ciphers[i].save(resp);
    
    if (server_socket >= 0) {
        send_packet(server_socket, MSG_QKV_DIRECT_LEECHER_FINAL_REQ, my_id, resp.str());
    }
}
void Leecher::handle_erf_result(const PacketHeader& h, const string& body) {
    stringstream ss(body);
    Ciphertext res;
            std::cout << __FILE__ << ":" << __LINE__ << "\tTIME:"<<get_absolute_microseconds() << std::endl;

    int num_chunks;
    int rows = 4 * EMBEDDINGSIZE;
    int cols = TOKENSIZE;
    ss.read(reinterpret_cast<char*>(&num_chunks), sizeof(num_chunks));


    vector<int64_t> flat_sin;
    
    size_t estimated_size = num_chunks * encoder_sin->slot_count();
    flat_sin.reserve(estimated_size);

    for (size_t i = 0; i < num_chunks; ++i) {
        Ciphertext cipher_sin;
        Plaintext plain_sin;
        vector<int64_t> chunk_vec_sin;

        try {
            cipher_sin.load(context_sin, ss);
            decryptor_sin->decrypt(cipher_sin, plain_sin);
            encoder_sin->decode(plain_sin, chunk_vec_sin);

            flat_sin.insert(flat_sin.end(), chunk_vec_sin.begin(), chunk_vec_sin.end());
        } catch (const std::exception& e) {
            cerr << "Error processing chunk " << i << ": " << e.what() << endl;
            return;
        }
    }

            std::cout << __FILE__ << ":" << __LINE__ << "\tTIME:"<<get_absolute_microseconds() << std::endl;

    vector<vector<double>> matrix_sin(rows, vector<double>(cols));

    size_t total_elements = rows * cols;
    
    if (flat_sin.size() < total_elements) {
        cerr << "Error: Decrypted data size (" << flat_sin.size() 
             << ") is smaller than matrix dimensions (" << total_elements << ")" << endl;
        return;
    }

    size_t flat_idx = 0;
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {

            matrix_sin[r][c] = flat_sin[flat_idx];
            flat_idx++;
        }
    }

            std::cout << __FILE__ << ":" << __LINE__ << "\tTIME:"<<get_absolute_microseconds() << std::endl;

    
    my_mlp_share = matrix_sin;
    
    
    if(sin_st == sin_coff.size()){
        if(PRINTTENSOR)cout << "erf finish" << endl;
        for(int i = 0; i < my_mlp_share.size(); i++){
            for(int j = 0; j < my_mlp_share[0].size(); j++){
                my_mlp_share[i][j] = my_mlp_share[i][j] / get_scale_sin() / get_scale_sin();
            }
        }
        if(PRINTTENSOR)print(my_mlp_share);
    }
                std::cout << __FILE__ << ":" << __LINE__ << "\tTIME:"<<get_absolute_microseconds() << std::endl;

}


void Leecher::handle_gelu_result(const PacketHeader& h, const string& body) {
    stringstream ss(body);
    Ciphertext res;

    int num_chunks;
    int rows = 4 * EMBEDDINGSIZE;
    int cols = TOKENSIZE;
    ss.read(reinterpret_cast<char*>(&num_chunks), sizeof(num_chunks));

    vector<int64_t> flat_sin;
    
    size_t estimated_size = num_chunks * encoder_sin->slot_count();
    flat_sin.reserve(estimated_size);

    for (size_t i = 0; i < num_chunks; ++i) {
        Ciphertext cipher_sin;
        Plaintext plain_sin;
        vector<int64_t> chunk_vec_sin;

        try {
            cipher_sin.load(context_sin, ss);
            decryptor_sin->decrypt(cipher_sin, plain_sin);
            encoder_sin->decode(plain_sin, chunk_vec_sin);

            flat_sin.insert(flat_sin.end(), chunk_vec_sin.begin(), chunk_vec_sin.end());
        } catch (const std::exception& e) {
            cerr << "Error processing chunk " << i << ": " << e.what() << endl;
            return;
        }
    }

    vector<vector<double>> matrix_sin(rows, vector<double>(cols));
    size_t total_elements = rows * cols;
    
    if (flat_sin.size() < total_elements) {
        cerr << "Error: Decrypted data size (" << flat_sin.size() 
             << ") is smaller than matrix dimensions (" << total_elements << ")" << endl;
        return;
    }

    double scale = get_scale_sin();
    double scale_sq_inv = 1.0 ;

    size_t flat_idx = 0;
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            
            // 1.              Xc   Yc      
            double x = my_mlp_share[r][c];
            double x_bak = my_mlp_share_bak[r][c];
            
            int64_t x_int = static_cast<int64_t>(std::round(scale * (x * scale_sq_inv)));
            int64_t y_int = static_cast<int64_t>(std::round(scale * (x_bak * scale_sq_inv)));
            // 2.           Xc * Yc
            int64_t local_share = x_int * y_int;
            // cout << x << "\t" << x_bak << "\t" << flat_sin[flat_idx] << "\t" <<  local_share << endl;
            
            // 3.                    
            matrix_sin[r][c] = flat_sin[flat_idx] + local_share;
            
            flat_idx++;
        }
    }

    my_mlp_share = matrix_sin;
    
    if(PRINTTENSOR) cout << "gelu finish" << endl;
    
    // 4.      scale^2       
    for(int i = 0; i < my_mlp_share.size(); i++){
        for(int j = 0; j < my_mlp_share[0].size(); j++){
            my_mlp_share[i][j] = my_mlp_share[i][j] / get_scale_sin() / get_scale_sin();
        }
    }
    
    if(PRINTTENSOR) print(my_mlp_share);
}
void Leecher::handle_softmax_result(const PacketHeader& h, const string& body) {
    stringstream ss(body);
    Ciphertext res;

    int num_chunks;
    int rows = my_qk_share.size();
    int cols = my_qk_share[0].size();
    ss.read(reinterpret_cast<char*>(&num_chunks), sizeof(num_chunks));


    vector<int64_t> flat_sin;
    
    size_t estimated_size = num_chunks * encoder_sin->slot_count();
    flat_sin.reserve(estimated_size);
    
    for (size_t i = 0; i < num_chunks; ++i) {
        Ciphertext cipher_sin;
        Plaintext plain_sin;
        vector<int64_t> chunk_vec_sin;

        try {
            cipher_sin.load(context_sin, ss);
            decryptor_sin->decrypt(cipher_sin, plain_sin);
            encoder_sin->decode(plain_sin, chunk_vec_sin);

            flat_sin.insert(flat_sin.end(), chunk_vec_sin.begin(), chunk_vec_sin.end());
        } catch (const std::exception& e) {
            cerr << "Error processing chunk " << i << ": " << e.what() << endl;
            return;
        }
    }

    
    vector<vector<double>> matrix_sin(rows, vector<double>(cols));

    size_t total_elements = rows * cols;
    
    if (flat_sin.size() < total_elements) {
        cerr << "Error: Decrypted data size (" << flat_sin.size() 
             << ") is smaller than matrix dimensions (" << total_elements << ")" << endl;
        return;
    }

    size_t flat_idx = 0;
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {

            matrix_sin[r][c] = flat_sin[flat_idx];
            flat_idx++;
        }
    }


    
    my_qk_share = matrix_sin;
    
    
    if(sin_st == softmaxcoff.size()){
        sin_st = 0;
        if(PRINTTENSOR)cout << "softmax finish" << endl;
        for(int i = 0; i < my_qk_share.size(); i++){
            for(int j = 0; j < my_qk_share[0].size(); j++){
                my_qk_share[i][j] = my_qk_share[i][j] / get_scale_sin() / get_scale_sin();
            }
        }
    }
    if(PRINTTENSOR)print(my_qk_share);
}
void Leecher::send_keys() {
    stringstream ss;
    rlk_alt.save(ss);
    glk_alt.save(ss); // <-- [  ]            

    string data = ss.str();
    
    if (server_socket >= 0) {
        send_packet(server_socket, MSG_KEYS, my_id, data);
    }
    if (seeder_socket >= 0) {
        send_packet(seeder_socket, MSG_KEYS, my_id, data);
    }
    cout << "Leecher " << my_id << ": Sent keys to server and seeder" << endl;
    sever_listener();
}


// void Leecher::send_exp_direct_server() {
//     // cout << "input scale 1000" << endl;
//     vector<vector<double>> qk_matrix = my_qk_share; 

//     vector<double> all_values;
//     for (const auto& row : qk_matrix) {
//         for (double val : row) {
//             val /= 1000;
//             all_values.push_back(1.0 + val / (double)(1 << EXPITER));

//         }
//     }

//     size_t total_len = all_values.size();
//     if (total_len == 0) return;
//     size_t slot_count = encoder_alt->slot_count();
//     size_t num_ciphertexts = (total_len + slot_count - 1) / slot_count;
//     stringstream ss;
    
//     int count_header = static_cast<int>(num_ciphertexts);
//     ss.write(reinterpret_cast<const char*>(&count_header), sizeof(count_header));


//     for (size_t i = 0; i < num_ciphertexts; ++i) {
//         size_t start_idx = i * slot_count;
//         size_t end_idx = min(start_idx + slot_count, total_len);
        
//         vector<double> batch(all_values.begin() + start_idx, all_values.begin() + end_idx);

//         Plaintext plain;
//         encoder_alt->encode(batch, get_scale_alt(), plain);
        
//         Ciphertext ct;
//         encryptor_alt->encrypt_symmetric(plain, ct);
        
//         ct.save(ss); 
//     }
//     string data = ss.str();
//     if (server_socket >= 0) {
//         send_packet(server_socket, MSG_EXP_DIRECT_LEECHER_REQ, my_id, data);
//     }
//     sever_listener();
// }



void Leecher::send_qk_mul_v_direct_server(double div) {
    vector<vector<double>> qk_matrix = my_qk_share; 

    // ---- [  ] BFV        ----
    size_t vec_len = TOKENSIZE * HEAD;
    size_t total_slots = encoder_alt->slot_count();
    size_t row_size = total_slots / 2; // BFV         
    
    //            chunk        
    int chunks_per_row = std::max((size_t)1, row_size / vec_len);
    int chunks_per_ct = chunks_per_row * 2;
    int packed_ct_num = (TOKENSIZE + chunks_per_ct - 1) / chunks_per_ct;

    stringstream ss;
    ss.write(reinterpret_cast<const char*>(&packed_ct_num), sizeof(packed_ct_num));

    std::cout << __FILE__ << ":" << __LINE__ << "\tTIME:"<<get_absolute_microseconds() << std::endl;

    for (int p = 0; p < packed_ct_num; ++p) {
        vector<double> packed_vec(total_slots, 0.0);
        
        for (int c = 0; c < chunks_per_ct; ++c) {
            int original_idx = p * chunks_per_ct + c;
            if (original_idx < TOKENSIZE) {
                // [    ]    BFV                     
                int row = c / chunks_per_row;
                int col = c % chunks_per_row;
                int offset = row * row_size + col * vec_len;
                
                std::copy(qk_matrix[original_idx].begin(), qk_matrix[original_idx].end(), 
                          packed_vec.begin() + offset);
            }
        }

        Plaintext plain;
        encoder_alt->encode(packed_vec, get_scale_alt(), plain);
        Ciphertext ct;
        encryptor_alt->encrypt_symmetric(plain, ct);
        ct.save(ss); 
    }

    Plaintext div_plain;
    encoder_alt->encode(div, get_scale_alt(), div_plain);
    encryptor_alt->encrypt_symmetric(div_plain).save(ss);
    string data = ss.str();
    
    std::cout << __FILE__ << ":" << __LINE__ << "\tTIME:"<<get_absolute_microseconds() << std::endl;

    if (server_socket >= 0) {
        send_packet(server_socket, MSG_QK_MUL_V_DIRECT_LEECHER_REQ, my_id, data);
    }
    
    std::cout << __FILE__ << ":" << __LINE__ << "\tTIME:"<<get_absolute_microseconds() << std::endl;
    sever_listener();
}
void Leecher::send_erf_direct_server() {

    if (my_mlp_share.empty()) return;
    size_t rows = my_mlp_share.size();
    size_t cols = my_mlp_share[0].size();
    size_t total_elements = rows * cols;


    size_t slot_count = encoder_sin->slot_count(); 

    vector<double> flattened_data;
    flattened_data.reserve(total_elements);
    for (const auto& row : my_mlp_share) {
        flattened_data.insert(flattened_data.end(), row.begin(), row.end());
    }

    stringstream ss;

    int num_chunks = (total_elements + slot_count - 1) / slot_count;
    ss.write(reinterpret_cast<const char*>(&num_chunks), sizeof(num_chunks));

    double scale = get_scale_sin();
    double scale_sq_inv = 1.0 / (scale * scale);
    if(sin_st == 0){
        scale_sq_inv = 1;
        my_mlp_share_bak = my_mlp_share;
    }
    if(sin_st == sin_coff.size()){
        cout << "coff error" << endl;
        exit(1);
    }
    sin_st++;
    std::cout << __FILE__ << ":" << __LINE__ << "\tTIME:"<<get_absolute_microseconds() << std::endl;

    for (size_t i = 0; i < total_elements; i += slot_count) {
        size_t current_chunk_size = std::min(slot_count, total_elements - i);
        
        // vector<int64_t> chunk_sin(flattened_data.begin() + i, flattened_data.begin() + i + current_chunk_size);
        // vector<int64_t> chunk_cos = chunk_sin; //       cos

        // std::transform(chunk_sin.begin(), chunk_sin.end(), chunk_sin.begin(), 
        //     [scale, scale_sq_inv](int64_t x) { 
        //         return static_cast<int64_t>(scale * std::sin(x * scale_sq_inv)); 
        //     });
        // std::transform(chunk_cos.begin(), chunk_cos.end(), chunk_cos.begin(), 
        //     [scale, scale_sq_inv](int64_t x) { 
        //         return static_cast<int64_t>(scale * std::cos(x * scale_sq_inv)); 
        //     });



        vector<int64_t> chunk_sin;
        vector<int64_t> chunk_cos;
        chunk_sin.reserve(current_chunk_size);
        chunk_cos.reserve(current_chunk_size);
        for (size_t j = 0; j < current_chunk_size; ++j) {
            double x = flattened_data[i + j]; 
            
            chunk_sin.push_back(static_cast<int64_t>(std::round(scale * std::sin(x * scale_sq_inv))));
            chunk_cos.push_back(static_cast<int64_t>(std::round(scale * std::cos(x * scale_sq_inv))));
        }

        Plaintext plain_sin, plain_cos;
        encoder_sin->encode(chunk_sin, plain_sin);
        encoder_sin->encode(chunk_cos, plain_cos);

        encryptor_sin->encrypt_symmetric(plain_sin).save(ss);
        encryptor_sin->encrypt_symmetric(plain_cos).save(ss);
    }

    string data = ss.str();


    if (server_socket >= 0) {
        send_packet(server_socket, MSG_ERF_DIRECT_LEECHER_REQ, my_id, data);
    }
    std::cout << __FILE__ << ":" << __LINE__ << "\tTIME:"<<get_absolute_microseconds() << std::endl;

    sever_listener();
}


void Leecher::send_gelu_direct_server() {

    //           
    if (my_mlp_share.empty() || my_mlp_share_bak.empty()) return;
    
    size_t rows = my_mlp_share.size();
    size_t cols = my_mlp_share[0].size();
    size_t total_elements = rows * cols;

    size_t slot_count = encoder_sin->slot_count(); 

    //      my_mlp_share   my_mlp_share_bak
    vector<double> flattened_data;
    vector<double> flattened_data_bak;
    flattened_data.reserve(total_elements);
    flattened_data_bak.reserve(total_elements);
    
    for (size_t i = 0; i < rows; ++i) {
        flattened_data.insert(flattened_data.end(), my_mlp_share[i].begin(), my_mlp_share[i].end());
        flattened_data_bak.insert(flattened_data_bak.end(), my_mlp_share_bak[i].begin(), my_mlp_share_bak[i].end());
    }

    stringstream ss;

    int num_chunks = (total_elements + slot_count - 1) / slot_count;
    ss.write(reinterpret_cast<const char*>(&num_chunks), sizeof(num_chunks));

    double scale = get_scale_sin();
    double scale_sq_inv = 1.0 ;

    for (size_t i = 0; i < total_elements; i += slot_count) {
        size_t current_chunk_size = std::min(slot_count, total_elements - i);
        
        vector<int64_t> chunk_sin;
        vector<int64_t> chunk_cos;
        chunk_sin.reserve(current_chunk_size);
        chunk_cos.reserve(current_chunk_size);
        
        for (size_t j = 0; j < current_chunk_size; ++j) {
            // x        x_bak        
            double x = flattened_data[i + j]; 
            double x_bak = flattened_data_bak[i + j]; 
            
            chunk_sin.push_back(static_cast<int64_t>(std::round(scale * (x * scale_sq_inv))));
            chunk_cos.push_back(static_cast<int64_t>(std::round(scale * (x_bak * scale_sq_inv))));
        }

        Plaintext plain_sin, plain_cos;
        encoder_sin->encode(chunk_sin, plain_sin);
        encoder_sin->encode(chunk_cos, plain_cos); 
        encryptor_sin->encrypt_symmetric(plain_sin).save(ss);
        encryptor_sin->encrypt_symmetric(plain_cos).save(ss);
    }

    string data = ss.str();

    if (server_socket >= 0) {
        send_packet(server_socket, MSG_GELU_DIRECT_LEECHER_REQ, my_id, data);
    }

    sever_listener();
}




void Leecher::send_softmax_direct_server() {
    vector<vector<double>> qk_matrix = my_qk_share; 

    if (qk_matrix.empty()) return;
    size_t rows = qk_matrix.size();
    size_t cols = qk_matrix[0].size();
    size_t total_elements = rows * cols;

    if(PRINTTENSOR) print(qk_matrix);

    size_t slot_count = encoder_sin->slot_count(); 

    vector<double> flattened_data;
    flattened_data.reserve(total_elements);
    for (const auto& row : qk_matrix) {
        flattened_data.insert(flattened_data.end(), row.begin(), row.end());
    }

    stringstream ss;

    int num_chunks = (total_elements + slot_count - 1) / slot_count;
    ss.write(reinterpret_cast<const char*>(&num_chunks), sizeof(num_chunks));

    double scale = get_scale_sin();
    double scale_sq_inv = 1.0 / (scale * scale);
    if(sin_st == 0){
        scale_sq_inv = 1;
    }
    if(sin_st == softmaxcoff.size()){
        cout << "coff error" << endl;
        exit(1);
    }
    sin_st++;
    
    for (size_t i = 0; i < total_elements; i += slot_count) {
        size_t current_chunk_size = std::min(slot_count, total_elements - i);
        
        // vector<int64_t> chunk_sin(flattened_data.begin() + i, flattened_data.begin() + i + current_chunk_size);
        // vector<int64_t> chunk_cos = chunk_sin; //       cos

        // std::transform(chunk_sin.begin(), chunk_sin.end(), chunk_sin.begin(), 
        //     [scale, scale_sq_inv](int64_t x) { 
        //         return static_cast<int64_t>(scale * std::sin(x * scale_sq_inv)); 
        //     });
        // std::transform(chunk_cos.begin(), chunk_cos.end(), chunk_cos.begin(), 
        //     [scale, scale_sq_inv](int64_t x) { 
        //         return static_cast<int64_t>(scale * std::cos(x * scale_sq_inv)); 
        //     });




        vector<int64_t> chunk_sin;
        vector<int64_t> chunk_cos;
        chunk_sin.reserve(current_chunk_size);
        chunk_cos.reserve(current_chunk_size);
        for (size_t j = 0; j < current_chunk_size; ++j) {
            double x = flattened_data[i + j]; 
            chunk_sin.push_back(static_cast<int64_t>(std::round(scale * std::sin(x * scale_sq_inv))));
            chunk_cos.push_back(static_cast<int64_t>(std::round(scale * std::cos(x * scale_sq_inv))));
        }

        Plaintext plain_sin, plain_cos;
        encoder_sin->encode(chunk_sin, plain_sin);
        encoder_sin->encode(chunk_cos, plain_cos);

        encryptor_sin->encrypt_symmetric(plain_sin).save(ss);
        encryptor_sin->encrypt_symmetric(plain_cos).save(ss);
    }

    string data = ss.str();


    if (server_socket >= 0) {
        send_packet(server_socket, MSG_SOFTMAX_DIRECT_LEECHER_REQ, my_id, data);
    }
    
    sever_listener();
}

void Leecher::send_input_pool(vector<vector<double>> matrix) {
    assert(matrix.size() == EMBEDDINGSIZE);
    assert(matrix[0].size() == TOKENSIZE);
    this->mlp_st++;

    int st = my_id * TOKENSIZE;
    int ed = st + TOKENSIZE;
    int degree = context.key_context_data()->parms().poly_modulus_degree();
    stringstream ss;
    
    int cipher_num = matrix.size();
    ss.write(reinterpret_cast<const char*>(&cipher_num), sizeof(cipher_num));
    for(int j = 0; j < cipher_num; j++){
        vector<double> vec(degree,0);
        for(int i = 0; i < matrix[0].size(); i++){
            vec[i+st] = matrix[j][i];
        }
        Plaintext plain;

        encoder->encode_coff(vec, get_scale(), plain);
        Ciphertext ct;
        encryptor->encrypt_symmetric(plain,ct);
        
        int degree = ct.poly_modulus_degree();
        int size = ct.coeff_modulus_size();

        for(int j = 0; j < size; j++){
            for(int i = 0; i < degree; i++){
                ct.data(1)[j * degree + i] = 0;
            }
        }
        evaluator->transform_from_ntt_inplace(ct); 

        
        for(int j = 0; j < size; j++){
            for(int i = 0; i < degree; i++){
                if(!(i>=st&i<ed))ct.data(0)[j * degree + i] = 0;
            }
        }
            
        
        ct.save(ss);
    }
    string data = ss.str();

    if (seeder_socket >= 0) {
        send_packet(seeder_socket, MSG_INPUT_MLP_LEECHER_REQ, my_id, data);
    }
    seeder_listener();
}



void Leecher::send_mlp_pool() {


    int st = my_id * TOKENSIZE;
    int ed = st + TOKENSIZE;
    int degree = context.key_context_data()->parms().poly_modulus_degree();
    stringstream ss;
    

    
    vector<vector<double>> matrix; 
    matrix.resize(EMBEDDINGSIZE);
    for(int i = 0; i < EMBEDDINGSIZE; i++)matrix[i].resize(TOKENSIZE);

    this->mlp_st++;
    if(this->mlp_st == 2){
        for(int i = 0; i < TOKENSIZE; i++){
            for(int j = 0; j < EMBEDDINGSIZE; j++){
                matrix[j][i] = my_qkv_share[j % (EMBEDDINGSIZE / HEAD)  ][i + j / (EMBEDDINGSIZE / HEAD) * TOKENSIZE];
            }
        }        
        my_mlp_share = matrix;
    }else{
        matrix = my_mlp_share;
    }


    
    int cipher_num = matrix.size();
    ss.write(reinterpret_cast<const char*>(&cipher_num), sizeof(cipher_num));


    auto now = std::chrono::system_clock::now();
    
    for(int j = 0; j < cipher_num; j++){
        vector<double> vec(degree,0);
        for(int i = 0; i < matrix[0].size(); i++){
            vec[i+st] = matrix[j][i];
        }
        Plaintext plain;

        encoder->encode_coff(vec, get_scale(), plain);
        Ciphertext ct;
        encryptor->encrypt_symmetric(plain,ct);
        
        int degree = ct.poly_modulus_degree();
        int size = ct.coeff_modulus_size();

        for(int j = 0; j < size; j++){
            for(int i = 0; i < degree; i++){
                ct.data(1)[j * degree + i] = 0;
            }
        }
        evaluator->transform_from_ntt_inplace(ct); 

        
        for(int j = 0; j < size; j++){
            for(int i = 0; i < degree; i++){
                if(!(i>=st&i<ed))ct.data(0)[j * degree + i] = 0;
            }
        }
            
        
        ct.save(ss);
    }

    string data = ss.str();
    if (seeder_socket >= 0) {
        send_packet(seeder_socket, MSG_MLP_LEECHER_REQ, my_id, data);
    }
    seeder_listener();
}



// void Leecher::send_qk_pool(vector<vector<double>> matrix) {
//     assert(matrix.size() == 2 * EMBEDDINGSIZE);
//     assert(matrix[0].size() == TOKENSIZE);


//     int st = my_id * TOKENSIZE;
//     int ed = st + TOKENSIZE;
//     int degree = context.key_context_data()->parms().poly_modulus_degree();
//     string data;
//     int cipher_num = matrix.size();
//     data.append((char*)&cipher_num, sizeof(cipher_num));
//     for(int j = 0; j < cipher_num; j++){
//         vector<double> vec(degree/2,0);
//         for(int i = 0; i < matrix[j].size(); i++){
//             vec[i+st] = matrix[j][i] * get_scale();
//         }
//         Plaintext plain;
        
//         encoder->encode(vec, 1, plain);
        
//         Ciphertext ct;
//         encryptor->encrypt_symmetric(plain,ct);
        
//         int degree = ct.poly_modulus_degree();
//         int size = ct.coeff_modulus_size();

//         // for(int j = 0; j < size; j++){
//         //     for(int i = 0; i < 10; i++){
//         //         std::cout << __FILE__ << ":" << __LINE__ << std::endl;
                
//         //         cout << ct.data(1)[j * degree + i] << endl;;
//         //     }
//         // }

//         auto context_data = context.get_context_data(ct.parms_id());
//         size_t coeff_modulus_size = context_data->parms().coeff_modulus().size();
//         size_t poly_size = degree * coeff_modulus_size;

//         Plaintext temp_plain;
        
//         temp_plain.resize(poly_size);

//         temp_plain.parms_id() = ct.parms_id(); 
//         temp_plain.scale() = ct.scale();

//         const uint64_t* c0_ptr = ct.data(0);
//         uint64_t* plain_ptr = temp_plain.data();
//         std::copy_n(c0_ptr, poly_size, plain_ptr);
    
    
//         vector<complex<double>> decoded_garbage;
//         encoder->decode(temp_plain, decoded_garbage);




//         {
//             Plaintext c0;
//             for(int i = 100; i < 1000; i++){
//                 decoded_garbage[i] = 0;
//             }
//             encoder->encode(decoded_garbage, 1, c0);
            
//             std::copy_n(c0.data(), degree * size, ct.data(0));
//             Ciphertext c = ct;
//             Plaintext p;
//             decryptor->decrypt(c, p);
//             vector<complex<double>> tmp;
//             encoder->decode(p, tmp);
//             for(int j = 0; j < 16; j++){
//                 cout << j << " " << tmp[j] /get_scale() << " ";
//             }
//             cout << endl << endl;
//         }




//         data.append((char*)decoded_garbage.data()+st,sizeof(complex<double>) * TOKENSIZE);

//     }
//     // string data = ss.str();

//     if (seeder_socket >= 0) {
//         send_packet(seeder_socket, MSG_QK_POOL_REQ, my_id, data);
//         cout << "Leecher " << my_id << ": Sent pool request with size " << matrix.size() << endl;
//     }
//     seeder_listener();
// }


