/*
----------------------------------------------------------------------------------
-- Company:        National University of Singapore
-- Engineer:       Zhu Wenbo
--
-- Module Name:    avg_pool_ping_pong
-- Project Name:   VNN (Verilog Neural Network)
-- Target Devices: AMD Kria KV260 Vision AI Starter Kit
-- Description:    Global average pooling with channel accumulation and scaled
--                 output. Five datapath stages from Read1 through Out, including
--                 read-delay substages, with four register boundaries.
--
-- License:        MIT License
----------------------------------------------------------------------------------
*/

`timescale 1ns / 1ps

module avg_pool_ping_pong #(
        parameter width          = 16,
        parameter C_DIM          = 128,
        parameter IN_W           = 8,
        parameter IN_H           = 8,
        parameter A_depth_bits   = $clog2(C_DIM * IN_H * IN_W),
        parameter RES_depth_bits = $clog2(C_DIM)
    ) (
        // Clock, Reset, and Frame Handshake
        input      clk,
        input      rst,
        input      consumer_ready,      // Upstream input bank is full
        input      producer_ready,      // Downstream output bank is empty
        output reg consumer_frame_done, // Release the input bank
        output reg producer_frame_done, // Commit the output bank

        // Input Memory
        output reg                         A_read_en,
        output        [A_depth_bits - 1:0] A_read_address,
        input  signed [width - 1:0]        A_read_data_out,

        // Result Memory
        output                               RES_write_en,
        output        [RES_depth_bits - 1:0] RES_write_address,
        output signed [width - 1:0]          RES_write_data_in
    );

    // ===========================================================================
    // INTERNAL SIGNAL DECLARATIONS
    // ===========================================================================

    // ---------------------------------------------------------------------------
    // Parameters and FSM States
    // ---------------------------------------------------------------------------
    localparam NUMBER_OF_OUTPUT_WORDS = C_DIM;
    localparam SHIFT_AMOUNT           = $clog2(IN_H * IN_W);
    localparam ACC_WIDTH              = width + SHIFT_AMOUNT;
    localparam IDLE                   = 4'b1000;
    localparam COMPUTE                = 4'b0100;
    localparam FLUSH                  = 4'b0010;
    localparam FINISH                 = 4'b0001;

    // ---------------------------------------------------------------------------
    // FSM and Coordinate Counters
    // ---------------------------------------------------------------------------
    reg  [ 3:0]                state = IDLE;
    reg  [ 3:0]                n_state = IDLE;
    wire [$clog2(C_DIM) - 1:0] c;
    wire [$clog2(IN_H) - 1:0]  h;
    wire [$clog2(IN_W) - 1:0]  w;
    reg                        en_w;
    reg                        en_h;
    reg                        en_c;

    // ---------------------------------------------------------------------------
    // Stage 1: Read1 Signals
    // ---------------------------------------------------------------------------
    reg counter_clear_Read1;
    reg reset_acc_Read1;
    reg RES_write_en_Read1;

    // ---------------------------------------------------------------------------
    // Stage 1.1: Read2 Signals
    // ---------------------------------------------------------------------------
    reg reset_acc_Read2;
    reg RES_write_en_Read2;

    // ---------------------------------------------------------------------------
    // Stage 1.2: Read3 Signals
    // ---------------------------------------------------------------------------
    reg reset_acc_Read3;
    reg RES_write_en_Read3;

    // ---------------------------------------------------------------------------
    // Stage Acc Signals
    // ---------------------------------------------------------------------------
    reg                   reset_acc_Acc;
    reg                   RES_write_en_Acc;
    reg [ACC_WIDTH - 1:0] res_Acc;

    // ---------------------------------------------------------------------------
    // Stage Out Signals
    // ---------------------------------------------------------------------------
    reg                    RES_write_en_Out;
    reg  [ACC_WIDTH - 1:0] res_Out;
    wire [ACC_WIDTH - 1:0] res_shifted_Out;

    // ===========================================================================
    // FUNCTIONAL LOGIC
    // ===========================================================================

    /*-- Interface and Address Wiring --*/
    // Read each channel in row-major order.
    // Channel-major address: (c * IN_H * IN_W) + (h * IN_W) + w.
    assign A_read_address = (c * IN_H * IN_W) + (h * IN_W) + w;

    /*-- FSM State Register --*/
    always @(posedge clk)
        state <= n_state;

    /*-- FSM Next State and Control --*/
    always @(*) begin
        n_state = state;
        A_read_en = 0;
        counter_clear_Read1 = 0;
        consumer_frame_done = 1'b0;
        producer_frame_done = 1'b0;
        en_w = 0;
        en_h = 0;
        en_c = 0;
        reset_acc_Read1 = 0;
        RES_write_en_Read1 = 0;
        case (state)
            IDLE:
                begin
                    counter_clear_Read1 = 1'b1;
                    if (consumer_ready && producer_ready)
                        n_state = COMPUTE;
                end
            COMPUTE:
                begin
                    A_read_en = 1'b1;
                    // Accumulate all spatial positions in each channel.
                    // Start a new sum at the first pixel of each channel.
                    reset_acc_Read1 = (h == 0) && (w == 0);
                    // Write the average after the last pixel of the channel.
                    RES_write_en_Read1 = (h == IN_H - 1) && (w == IN_W - 1);
                    en_w = 1'b1;
                    en_h = en_w && (w == IN_W - 1);
                    en_c = en_h && (h == IN_H - 1);
                    if (en_c && (c == C_DIM - 1)) begin
                        n_state = FLUSH;
                    end
                end
            FLUSH:
                begin
                    if (RES_write_en && (RES_write_address == NUMBER_OF_OUTPUT_WORDS - 1)) begin
                        n_state = FINISH;
                    end
                end
            FINISH:
                begin
                    consumer_frame_done = 1'b1;
                    producer_frame_done = 1'b1;
                    n_state = IDLE;
                end
        endcase
    end

    /*-- Pipeline Register: Read1/Read2 --*/
    always @(posedge clk) begin
        if (!rst || counter_clear_Read1) begin
            reset_acc_Read2 <= 0;
            RES_write_en_Read2 <= 0;
        end
        else begin
            reset_acc_Read2 <= reset_acc_Read1;
            RES_write_en_Read2 <= RES_write_en_Read1;
        end
    end

    /*-- Pipeline Register: Read2/Read3 --*/
    always @(posedge clk) begin
        if (!rst || counter_clear_Read1) begin
            reset_acc_Read3 <= 0;
            RES_write_en_Read3 <= 0;
        end
        else begin
            reset_acc_Read3 <= reset_acc_Read2;
            RES_write_en_Read3 <= RES_write_en_Read2;
        end
    end

    /*-- Pipeline Register: Read3/Acc --*/
    always @(posedge clk) begin
        if (!rst || counter_clear_Read1) begin
            reset_acc_Acc <= 0;
            RES_write_en_Acc <= 0;
        end
        else begin
            reset_acc_Acc <= reset_acc_Read3;
            RES_write_en_Acc <= RES_write_en_Read3;
        end
    end

    /*-- Stage Acc: Channel Accumulation --*/
    always @(*) begin
        if (reset_acc_Acc) begin
            res_Acc = $signed(A_read_data_out);
        end
        else begin
            res_Acc = $signed(res_Out) + $signed(A_read_data_out);
        end
    end

    /*-- Pipeline Register: Acc/Out --*/
    always @(posedge clk) begin
        if (!rst || counter_clear_Read1) begin
            RES_write_en_Out <= 0;
            res_Out <= 0;
        end
        else begin
            RES_write_en_Out <= RES_write_en_Acc;
            res_Out <= res_Acc;
        end
    end

    /*-- Stage Out --*/
    assign res_shifted_Out = $signed(res_Out) >>> SHIFT_AMOUNT;

    /*-- Output --*/
    assign RES_write_en = RES_write_en_Out;
    // Retain the low width bits after scaling.
    assign RES_write_data_in = res_shifted_Out[width - 1:0];

    // ===========================================================================
    // MODULE INSTANTIATIONS
    // ===========================================================================

    Counter #(
                .ADDR_WIDTH ($clog2(IN_W)),
                .CNT_INIT   (0),
                .MAX_VAL    (IN_W - 1)
            ) w_cnt (
                .CLK    (clk),
                .RESET  (!rst || counter_clear_Read1),
                .ENABLE (en_w),
                .CNT    (w)
            );

    Counter #(
                .ADDR_WIDTH ($clog2(IN_H)),
                .CNT_INIT   (0),
                .MAX_VAL    (IN_H - 1)
            ) h_cnt (
                .CLK    (clk),
                .RESET  (!rst || counter_clear_Read1),
                .ENABLE (en_h),
                .CNT    (h)
            );

    Counter #(
                .ADDR_WIDTH ($clog2(C_DIM)),
                .CNT_INIT   (0),
                .MAX_VAL    (C_DIM - 1)
            ) c_cnt (
                .CLK    (clk),
                .RESET  (!rst || counter_clear_Read1),
                .ENABLE (en_c),
                .CNT    (c)
            );

    Counter #(
                .ADDR_WIDTH (RES_depth_bits),
                .CNT_INIT   (0),
                .MAX_VAL    (NUMBER_OF_OUTPUT_WORDS - 1)
            ) res_cnt (
                .CLK    (clk),
                .RESET  (!rst || counter_clear_Read1),
                .ENABLE (RES_write_en),
                .CNT    (RES_write_address)
            );

endmodule
