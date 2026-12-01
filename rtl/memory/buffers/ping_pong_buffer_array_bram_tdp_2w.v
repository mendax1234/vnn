/*
----------------------------------------------------------------------------------
-- Company:        National University of Singapore
-- Engineer:       Zhu Wenbo
--
-- Module Name:    ping_pong_buffer_array_bram_tdp_2w
-- Project Name:   VNN (Verilog Neural Network)
-- Target Devices: AMD Kria KV260 Vision AI Starter Kit
-- Description:    Two-write channel-partitioned ping-pong buffer with one TDP
--                 RAMB18 per channel. Ping and pong frames occupy the two
--                 halves of the same physical memory; Port A accepts one decoded
--                 producer write per channel while Port B reads the other frame
--                 with fixed three-cycle latency.
--
-- License:        MIT License
----------------------------------------------------------------------------------
*/

`timescale 1ns / 1ps

module ping_pong_buffer_array_bram_tdp_2w #(
        parameter DATA_WIDTH   = 16,
        parameter DEPTH_BITS   = 8,
        parameter NUM_CHANNELS = 64,
        parameter CHANNEL_BITS = $clog2(NUM_CHANNELS)
    ) (
        input                                clk,
        input                                rst,

        // Producer Write Port 0
        input                                producer_write_en_0,
        input  [CHANNEL_BITS-1:0]            producer_write_channel_0,
        input  [DEPTH_BITS-1:0]              producer_write_addr_0,
        input  [DATA_WIDTH-1:0]              producer_write_data_0,

        // Producer Write Port 1
        input                                producer_write_en_1,
        input  [CHANNEL_BITS-1:0]            producer_write_channel_1,
        input  [DEPTH_BITS-1:0]              producer_write_addr_1,
        input  [DATA_WIDTH-1:0]              producer_write_data_1,
        input                                producer_frame_done,
        output                               producer_ready,

        // Consumer Interface
        input                                consumer_read_en,
        input  [DEPTH_BITS-1:0]              consumer_read_addr,
        output [NUM_CHANNELS*DATA_WIDTH-1:0] consumer_read_data_bus,
        input                                consumer_frame_done,
        output                               consumer_ready
    );

    // ===========================================================================
    // INTERNAL SIGNAL DECLARATIONS
    // ===========================================================================

    // ---------------------------------------------------------------------------
    // Buffer Bank Handshake & Physical Read Addressing Signals
    // ---------------------------------------------------------------------------
    reg                 bank0_full;         // Lower address half holds unread frame
    reg                 bank1_full;         // Upper address half holds unread frame
    reg                 write_bank_sel;     // Active producer write half (0 or 1)
    reg                 read_bank_sel;      // Active consumer read half (0 or 1)
    wire [DEPTH_BITS:0] physical_read_addr; // Consumer read address with bank MSB

    // ---------------------------------------------------------------------------
    // Generate Loop Variables
    // ---------------------------------------------------------------------------
    genvar channel; // Channel memory index (0..NUM_CHANNELS-1)

    // ===========================================================================
    // DATAPATH & CONTROL LOGIC
    // ===========================================================================

    /*-- Handshake Ready & Physical Read Addressing --*/
    assign producer_ready     = write_bank_sel ? ~bank1_full : ~bank0_full;
    assign consumer_ready     = read_bank_sel ? bank1_full : bank0_full;
    assign physical_read_addr = {read_bank_sel, consumer_read_addr};

    /*-- Ping-Pong Bank State & Selector Control --*/
    always @(posedge clk) begin
        if (rst) begin
            bank0_full     <= 0;
            bank1_full     <= 0;
            write_bank_sel <= 0;
            read_bank_sel  <= 0;
        end
        else begin
            if (producer_frame_done && producer_ready) begin
                if (write_bank_sel)
                    bank1_full <= 1;
                else
                    bank0_full <= 1;
                write_bank_sel <= ~write_bank_sel;
            end
            if (consumer_frame_done && consumer_ready) begin
                if (read_bank_sel)
                    bank1_full <= 0;
                else
                    bank0_full <= 0;
                read_bank_sel <= ~read_bank_sel;
            end
        end
    end

    /*-- Simulation Channel-Collision Assertion --*/
    // The two Conv3 lanes always target adjacent, therefore distinct, channels.
    // synthesis translate_off
    always @(posedge clk) begin
        if (producer_ready && producer_write_en_0 && producer_write_en_1 &&
            (producer_write_channel_0 == producer_write_channel_1))
            $error("Combined-frame BRAM received two writes for one channel");
    end
    // synthesis translate_on

    // ===========================================================================
    // MODULE INSTANTIATIONS
    // ===========================================================================
    generate
        for (channel = 0; channel < NUM_CHANNELS; channel = channel + 1) begin : CHANNEL_MEMORIES
            wire                  select_0;            // Write port 0 targets this channel
            wire                  select_1;            // Write port 1 targets this channel
            wire                  write_en;            // Qualified channel write enable
            wire [DEPTH_BITS-1:0] write_addr;          // Muxed write address for channel
            wire [DATA_WIDTH-1:0] write_data;          // Muxed write data for channel
            wire [DEPTH_BITS:0]   physical_write_addr; // Write address with bank MSB
            wire [DATA_WIDTH-1:0] read_data;           // Port B read output for channel

            assign select_0            = producer_write_en_0 &&
                                         (producer_write_channel_0 == channel);
            assign select_1            = producer_write_en_1 &&
                                         (producer_write_channel_1 == channel);
            assign write_en            = producer_ready && (select_0 || select_1);
            assign write_addr          = select_0 ?
                                         producer_write_addr_0 : producer_write_addr_1;
            assign write_data          = select_0 ?
                                         producer_write_data_0 : producer_write_data_1;
            assign physical_write_addr = {write_bank_sel, write_addr};

            memory_bram_tdp #(
                                .width      (DATA_WIDTH),
                                .depth_bits (DEPTH_BITS + 1)
                            ) channel_ram (
                                .clk             (clk),

                                // Port A (Producer Write)
                                .port_a_enable   (write_en),
                                .port_a_write_en (write_en),
                                .port_a_address  (physical_write_addr),
                                .port_a_data_in  (write_data),

                                // Explicitly Unconnected Outputs
                                .port_a_data_out (),

                                // Port B (Consumer Read)
                                .port_b_enable   (consumer_read_en && consumer_ready),
                                .port_b_write_en (1'b0),
                                .port_b_address  (physical_read_addr),
                                .port_b_data_in  ({DATA_WIDTH{1'b0}}),
                                .port_b_data_out (read_data)
                            );

            assign consumer_read_data_bus[channel*DATA_WIDTH +: DATA_WIDTH] = read_data;
        end
    endgenerate

endmodule
