#pragma once

#include <array>
#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <utility>

// Keep the GGUF metadata tables in the binary. Their keys are small enums,
// so loading a model needs neither tree construction nor pointer chasing.
template <typename Key, typename Value, Key Last>
class mini_metadata_table {
    struct entry {
        Value value{};
        bool present = false;
    };

    std::array<entry, static_cast<std::size_t>(Last) + 1> entries{};

public:
    constexpr mini_metadata_table(std::initializer_list<std::pair<Key, Value>> values) {
        for (const auto & [key, value] : values) {
            entry & slot = entries[static_cast<std::size_t>(key)];
            if (!slot.present) {
                slot.value = value;
                slot.present = true;
            }
        }
    }

    constexpr bool contains(Key key) const {
        const auto index = static_cast<std::size_t>(key);
        return index < entries.size() && entries[index].present;
    }

    const Value & at(Key key) const {
        if (!contains(key)) {
            throw std::out_of_range("Unknown GGUF metadata key");
        }
        return entries[static_cast<std::size_t>(key)].value;
    }
};
