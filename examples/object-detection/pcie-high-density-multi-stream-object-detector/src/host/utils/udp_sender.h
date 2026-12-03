// Copyright 2026 SiMa Technologies, Inc.
// SPDX-License-Identifier: Apache-2.0

// A nonblocking UDP socket that sends datagrams to one host and port.

#pragma once

#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>

namespace pcie_high_density {

class UdpSender {
public:
  UdpSender(const std::string& host, int port) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_DGRAM;
    hints.ai_protocol = IPPROTO_UDP;
    addrinfo* result = nullptr;
    const std::string service = std::to_string(port);
    const int status = getaddrinfo(host.c_str(), service.c_str(), &hints, &result);
    if (status != 0) {
      throw std::runtime_error("failed to resolve Insight host " + host + ": " +
                               gai_strerror(status));
    }

    for (addrinfo* current = result; current; current = current->ai_next) {
      const int fd = socket(current->ai_family, current->ai_socktype | SOCK_NONBLOCK | SOCK_CLOEXEC,
                            current->ai_protocol);
      if (fd < 0) {
        continue;
      }
      socket_ = fd;
      std::memcpy(&address_, current->ai_addr, current->ai_addrlen);
      address_length_ = static_cast<socklen_t>(current->ai_addrlen);
      break;
    }
    freeaddrinfo(result);
    if (socket_ < 0) {
      throw std::runtime_error("failed to create Insight metadata UDP socket");
    }
  }

  ~UdpSender() {
    if (socket_ >= 0) {
      close(socket_);
    }
  }

  UdpSender(const UdpSender&) = delete;
  UdpSender& operator=(const UdpSender&) = delete;

  // False when the socket buffer is full or the send fails; the datagram is then dropped.
  bool send(std::string_view payload) const {
    const ssize_t sent = sendto(socket_, payload.data(), payload.size(), MSG_DONTWAIT,
                                reinterpret_cast<const sockaddr*>(&address_), address_length_);
    return sent == static_cast<ssize_t>(payload.size());
  }

private:
  int socket_ = -1;
  sockaddr_storage address_{};
  socklen_t address_length_ = 0;
};

} // namespace pcie_high_density
