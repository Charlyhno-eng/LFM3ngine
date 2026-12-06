#pragma once

#include "gguf.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Ranks are the positions in the GGUF array. Store the spelling once and
// index it with contiguous slots instead of allocating a hash node per merge.
class mini_bpe_merges {
    struct merge {
        size_t offset;
        size_t left_length;
    };

    std::vector<char> text;
    std::vector<merge> merges;
    std::vector<int> slots;
    size_t count = 0;

    std::pair<std::string_view, std::string_view> spelling(int rank) const {
        const auto [offset, left_length] = merges[rank];
        if (left_length == std::string_view::npos) {
            return {};
        }
        const size_t right = offset + left_length + 1;
        return {{text.data() + offset, left_length},
                {text.data() + right, merges[rank + 1].offset - right}};
    }

    size_t slot_for(std::string_view left, std::string_view right) const {
        const std::hash<std::string_view> hash;
        const size_t mask = slots.size() - 1;
        size_t slot = (hash(left) ^ (hash(right) << 1)) & mask;
        while (slots[slot] >= 0) {
            const auto [stored_left, stored_right] = spelling(slots[slot]);
            if (left == stored_left && right == stored_right) {
                break;
            }
            slot = (slot + 1) & mask;
        }
        return slot;
    }

public:
    void load(const gguf_context * ctx, int key) {
        const int n_merges = gguf_get_arr_n(ctx, key);
        size_t capacity = 1;
        while (capacity - capacity / 4 <= static_cast<size_t>(n_merges)) {
            if (capacity > slots.max_size() / 2) {
                throw std::length_error("BPE merge index is too large");
            }
            capacity *= 2;
        }
        slots.assign(capacity, -1);
        count = 0;

        merges.resize(static_cast<size_t>(n_merges) + 1);
        size_t bytes = 0;
        for (int i = 0; i < n_merges; ++i) {
            const std::string_view word = gguf_get_arr_str(ctx, key, i);
            if (word.size() > text.max_size() - bytes) {
                throw std::length_error("BPE merge text is too large");
            }
            merges[i] = {bytes, word.find(' ', 1)};
            bytes += word.size();
        }
        merges[n_merges] = {bytes, 0};
        text.resize(bytes);

        for (int i = 0; i < n_merges; ++i) {
            const size_t length = merges[i + 1].offset - merges[i].offset;
            if (length) {
                std::memcpy(text.data() + merges[i].offset, gguf_get_arr_str(ctx, key, i), length);
            }
            const auto [left, right] = spelling(i);
            const size_t slot = slot_for(left, right);
            if (slots[slot] < 0) {
                slots[slot] = i;
                ++count;
            }
        }
    }

    size_t size() const {
        return count;
    }

    int rank(std::string_view left, std::string_view right) const {
        return slots.empty() ? -1 : slots[slot_for(left, right)];
    }

    std::vector<std::string> serialize() const {
        int max_rank = -1;
        for (const int rank : slots) {
            max_rank = std::max(max_rank, rank);
        }
        std::vector<std::string> result(static_cast<size_t>(max_rank + 1));
        for (const int rank : slots) {
            if (rank >= 0) {
                const auto [left, right] = spelling(rank);
                result[rank] = std::string(left).append(" ").append(right);
            }
        }
        return result;
    }
};
