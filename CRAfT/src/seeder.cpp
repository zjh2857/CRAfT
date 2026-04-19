#include "../include/p2p.h"
#include <unistd.h>
#include <sstream>
#include <sys/socket.h>

Seeder::Seeder(int id, int p) : my_id(id), port(p), context(get_context()), evaluator(context), server_socket(-1), context_alt(get_context_alt()), evaluator_alt(context_alt), context_sin(get_context_sin()), evaluator_sin(context_sin)  {}

void Seeder::start() {
    {
        lock_guard<mutex> lock(g_nodes_mutex);
        for (auto& kv : g_nodes) {
            if (kv.second.role == 0) {
                while (server_socket < 0) {
                    server_socket = connect_to(kv.second.ip, kv.second.port);
                    if (server_socket < 0) {
                        sleep(1);
                    } else {
                        send_packet(server_socket, MSG_HELLO, my_id, "");
                        thread(&Seeder::handle_server_response, this).detach();
                        break;
                    }
                }
                break;
            }
        }
    }
    int degree = context.key_context_data()->parms().poly_modulus_degree();
    vector<vector<complex<double>>> tmp(EMBEDDINGSIZE,vector<complex<double>>(degree/2, 0));
    q_pool = tmp;
    k_pool = tmp;    
    int server_fd = setup_server_socket(port);
    if (server_fd < 0) {
        cerr << "Seeder failed to start on port " << port << endl;
        return;
    }
    
    cout << "Seeder " << my_id << " started on port " << port << endl;

    while (true) {
        int client_fd = accept(server_fd, nullptr, nullptr);
        if (client_fd >= 0) {
            thread(&Seeder::handle_client, this, client_fd).detach();
        }
    }
    close(server_fd);
}

// void Seeder::handle_server_response() {
//     while (true) {
//         PacketHeader h = recv_header(server_socket);
//         if (h.type == -1) break;
        

//         long long st = get_absolute_microseconds();
//         string body = recv_body(server_socket, h.size);
//         if (body.empty() && h.size > 0) break;

//         long long ed = get_absolute_microseconds();
//         lanData += h.size;
//         cout <<"[MSG] " << get_msg_name(h.type) << "[WAN] " << h.size << " speed" << 1.0 * h.size / (ed-st)<< endl;

//         if (h.type == MSG_MLP_SERVER_RESP) {
//             stringstream rs(body);
//             for (const auto& [key, value] : leecher_sockets) {
//                 send_packet(value, MSG_MLP_SEEDER_RESP, my_id, rs.str());
//             }
//             cout << "Seeder: Processed batch response for " << " ciphers" << endl;
//         }

//     }
    
//     close(server_socket);
//     server_socket = -1;
// }



void Seeder::handle_server_response() {
    while (true) {
        PacketHeader h = recv_header(server_socket);
        if (h.type == -1) break;
        
        long long st = get_absolute_microseconds();
        string body = recv_body(server_socket, h.size);
        if (body.empty() && h.size > 0) break;

        long long ed = get_absolute_microseconds();
        lanData += h.size;
        cout <<"[MSG] " << get_msg_name(h.type) << "[WAN] " << h.size << " speed" << 1.0 * h.size / (ed-st)<< endl;

        if (h.type == MSG_MLP_SERVER_RESP) {
            stringstream rs(body);
            string payload = rs.str(); 
            
            for (const auto& [key, value] : leecher_sockets) {
                {
                    {FileLock lock("/tmp/global_sync.lock");}
                    
                    send_packet(value, MSG_MLP_SEEDER_RESP, my_id, payload);
                    
                }                 
                std::cout << __FILE__ << ":" << __LINE__ << std::endl;
                
                usleep(10000); 
            }
            cout << "Seeder: Processed batch response for " << " ciphers" << endl;
        }
    }
    close(server_socket);
    server_socket = -1;
}


void Seeder::process_hello(int fd, int id) {
    lock_guard<mutex> lock(map_mutex);
    leecher_sockets[id] = fd;
    cout << "Seeder: Leecher " << id << " connected" << endl;
}
void Seeder::process_keys(int id, const string& body) {
    try {
        stringstream ss(body);
        RelinKeys rlk;
        rlk.load(context_alt, ss);
        lock_guard<mutex> lock(map_mutex);
        user_keys[id] = rlk;
        cout << "Seeder: Received keys from " << id << endl;
    } catch (...) {
        cerr << "Seeder: Failed to load keys from " << id << endl;
    }
}
void Seeder::process_pool_req(int id, const string& body) {
    try {
        stringstream ss(body);
        int vec_size = 0;
        ss.read((char*)&vec_size, sizeof(vec_size));
        
        vector<Ciphertext> tmp;
        for(int i = 0; i < vec_size; i++) {
            Ciphertext ct;
            ct.load(context, ss);
            tmp.push_back(ct);
        }
        unique_lock<mutex> lock(pool_mutex);
        cipher_pool.push_back(tmp);
        if (cipher_pool.size() >= MAXCLIENT) {
            auto batch = cipher_pool;
            cipher_pool.clear();
            lock.unlock();
            if (server_socket >= 0) process_batch(batch);
        }
        cout << "Seeder: Received pool request from " << id << endl;
    } catch (...) {
        cerr << "Seeder: Failed to process pool request from " << id << endl;
    }
}
void Seeder::process_direct_req(int fd, int id, const string& body) {
    try {
        stringstream ss(body);
        Ciphertext ct;
        ct.load(context, ss);
        
        lock_guard<mutex> lock(map_mutex);
        if (user_keys.count(id)) {
            evaluator.square_inplace(ct);
            evaluator.relinearize_inplace(ct, user_keys[id]);
            
            stringstream rs;
            ct.save(rs);
            send_packet(fd, MSG_DIRECT_SEEDER_RESP, my_id, rs.str());
            cout << "Seeder: Processed direct request from " << id << endl;
        }
    } catch (...) {
        cerr << "Seeder: Failed to process direct request from " << id << endl;
    }
}
void Seeder::cleanup_connection(int fd) {
    close(fd);
    lock_guard<mutex> lock(map_mutex);
    for (auto it = leecher_sockets.begin(); it != leecher_sockets.end(); ) {
        if (it->second == fd) {
            cout << "Seeder: Leecher " << it->first << " disconnected" << endl;
            it = leecher_sockets.erase(it);
        } else {
            ++it;
        }
    }
}
// void Seeder::process_qk_req(int id, const string& body){
//     stringstream ss(body);
//     std::cout << __FILE__ << ":" << __LINE__ << std::endl;
    
//     int vec_size = 0;
//     ss.read((char*)&vec_size, sizeof(vec_size));
//     int degree = context.key_context_data()->parms().poly_modulus_degree();
//     cout << vec_size << endl;
//     unique_lock<mutex> lock(pool_mutex);

//     std::cout << __FILE__ << ":" << __LINE__ << std::endl;
    
//     for(int i = 0; i < vec_size/2; i++){
//         ss.read((char*)q_pool[i].data() + sizeof(complex<double>) * id * TOKENSIZE, sizeof(complex<double>) * TOKENSIZE);
//     }
//     for(int i = 0; i < vec_size/2; i++){
//         ss.read((char*)k_pool[i].data() + sizeof(complex<double>) * id * TOKENSIZE, sizeof(complex<double>) * TOKENSIZE);
//     }
//     std::cout << __FILE__ << ":" << __LINE__ << std::endl;
    
//     qksize++;
//     if(qksize >= MAXCLIENT){
//         string data;
//         data.append((char*)&vec_size, sizeof(vec_size));
//         for(int i = 0; i < vec_size/2; i++){
//             data.append((char*)q_pool[i].data(),sizeof(complex<double>) * degree / 2);
//         }
//         for(int i = 0; i < vec_size/2; i++){
//             data.append((char*)k_pool[i].data(),sizeof(complex<double>) * degree / 2);
//         }
//         send_packet(server_socket, MSG_QK_BATCH_CALC_REQ, my_id, ss.str());
//         cout << "Seeder: Sent batch request for QK" << endl;
//         qksize = 0;
//     }
//     std::cout << __FILE__ << ":" << __LINE__ << std::endl;
    
// }

void Seeder::handle_client(int fd) {
    while (true) {
        PacketHeader h = recv_header(fd);
        if (h.type == -1) break;
        





        long long st = get_absolute_microseconds();
        string body = recv_body(fd, h.size);
        if (body.empty() && h.size > 0) break;
        long long ed = get_absolute_microseconds();
        lanData += h.size;
        cout <<"[MSG] " << get_msg_name(h.type) << "[LAN] " << h.size << " speed" << 1.0*h.size / (ed-st)<< endl;

        switch (h.type) {
            case MSG_HELLO:
                process_hello(fd, h.sender_id);
                break;
            case MSG_KEYS:
                process_keys(h.sender_id, body);
                break;
            case MSG_INPUT_MLP_LEECHER_REQ:
                process_pool_req(h.sender_id, body);
                
                break;
            case MSG_DIRECT_SEEDER_REQ:
                process_direct_req(fd, h.sender_id, body);
                break;
            // case MSG_QK_POOL_REQ:
            //     process_qk_req(h.sender_id, body);
            case MSG_MLP_LEECHER_REQ:
                process_pool_req(h.sender_id, body);
                break;
        }
    }
    cleanup_connection(fd);
}


void Seeder::process_batch(vector<vector<Ciphertext>>& batch) {
    if (server_socket < 0) return;

    stringstream ss;

    int count = batch[0].size();
    ss.write((char*)&count, sizeof(int));


    stringstream cts;
    for(int i = 0; i < batch[0].size(); i++){
        Ciphertext sum_ct = batch[0][i];
        for (size_t j = 1; j < batch.size(); ++j) {
            evaluator.add_inplace(sum_ct, batch[j][i]);
        }
        evaluator.transform_to_ntt_inplace(sum_ct); 
        sum_ct.save(ss);
    }

    send_packet(server_socket, MSG_MLP_SEEDER_REQ, my_id, ss.str());
    cout << "Seeder: Sent batch request for " << count << " users" << endl;
}

