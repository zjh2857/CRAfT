#include <iostream>
#include <vector>
#include <chrono>
#include <cstring>
#include <unistd.h>
#include <sys/socket.h>
#include <arpa/inet.h>

//              
void run_server(int port) {
    int server_fd = socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = INADDR_ANY;
    address.sin_port = htons(port);

    if (bind(server_fd, (struct sockaddr*)&address, sizeof(address)) < 0) {
        std::cerr << "      !   : " << port << "\n";
        return;
    }
    listen(server_fd, 3);

    std::cout << "[   ]        " << port << "...\n";
    int new_socket = accept(server_fd, nullptr, nullptr);
    if (new_socket < 0) {
        std::cerr << "      !\n";
        return;
    }
    std::cout << "[   ]            ...\n";

    char buffer[65536]; // 64KB      
    long long total_bytes = 0;
    auto start_time = std::chrono::steady_clock::now();

    while (true) {
        ssize_t bytes_read = read(new_socket, buffer, sizeof(buffer));
        if (bytes_read <= 0) {
            std::cout << "[   ]         \n";
            break;
        }
        total_bytes += bytes_read;

        auto now = std::chrono::steady_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::seconds>(now - start_time).count();
        
        //    1        
        if (duration >= 1) {
            double mbps = (total_bytes * 8.0 / 1000000.0) / duration; //       (Mbps)
            double mBps = (total_bytes / 1024.0 / 1024.0) / duration; //       (MB/s)
            std::cout << "    : " << mbps << " Mbps (" << mBps << " MB/s)\n";
            
            //      
            total_bytes = 0;
            start_time = std::chrono::steady_clock::now();
        }
    }
    close(new_socket);
    close(server_fd);
}

//           
void run_client(int port) {
    int sock = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in serv_addr{};
    serv_addr.sin_family = AF_INET;
    serv_addr.sin_port = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &serv_addr.sin_addr);

    std::cout << "[   ]      127.0.0.1:" << port << "...\n";
    if (connect(sock, (struct sockaddr*)&serv_addr, sizeof(serv_addr)) < 0) {
        std::cerr << "              !\n";
        return;
    }

    std::cout << "[   ]              ...\n";
    std::vector<char> buffer(65536, 'A'); // 64KB      
    while (true) {
        if (send(sock, buffer.data(), buffer.size(), 0) < 0) {
            std::cerr << "           \n";
            break;
        }
    }
    close(sock);
}

int main(int argc, char* argv[]) {
    if (argc != 3) {
        std::cerr << "  :\n"
                  << "         : " << argv[0] << " server <   >\n"
                  << "         : " << argv[0] << " client <   >\n";
        return 1;
    }

    std::string mode = argv[1];
    int port = std::stoi(argv[2]);

    if (mode == "server") {
        run_server(port);
    } else if (mode == "client") {
        run_client(port);
    } else {
        std::cerr << "    : " << mode << "\n";
    }

    return 0;
}