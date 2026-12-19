using System;

namespace Sts2AiMp.Core.Coordination;

public enum SeatControlMode
{
    Human = 0,
    AiPartner = 1,
}

public sealed class SeatTurnState
{
    public int Seat { get; }
    public SeatControlMode Control { get; set; }
    public bool Alive { get; set; } = true;
    public bool EndedTurn { get; set; }
    public bool Waiting { get; set; }
    public bool ForcedNoWait { get; set; }
    public ulong WaitSinceEpoch { get; set; }

    public SeatTurnState(int seat, SeatControlMode control)
    {
        Seat = seat;
        Control = control;
    }
}

/// <summary>
/// Event-driven WAIT and deadlock-prevention state machine for 2-4 player co-op combat.
///
/// Rules:
///   1. No fixed timers: when the policy chooses WAIT, the AI seat simply waits until any
///      other teammate plays a card, uses/discards a potion, or ends their turn.
///   2. Deadlock prevention (the sole hard rule constraint): if all OTHER alive seats that
///      have not ended their turn are already Waiting (or there are none), WAIT is masked
///      out (CanOfferWait == false) for this seat.
///   3. Concurrent WAIT race guard: if async replies cause every remaining alive non-ended
///      AI seat to enter Waiting with no active non-ended human seat left, the lowest seat
///      index is immediately woken up with ForcedNoWait = true.
///   4. Optional user emergency override ("Partner Go"): temporarily treats living human
///      seats as waiting for the remainder of the current turn so AI partners proceed.
/// </summary>
public sealed class WaitCoordinator
{
    private readonly SeatTurnState[] _seats;
    private bool _inCombat;
    private int _turnNumber;
    private bool _partnerGoThisTurn;

    public ulong BoardEpoch { get; private set; }
    public int SeatCount => _seats.Length;

    public WaitCoordinator(SeatControlMode[] seatControls)
    {
        if (seatControls.Length < 1 || seatControls.Length > 4)
        {
            throw new ArgumentOutOfRangeException(nameof(seatControls), "Seat count must be 1..4.");
        }
        _seats = new SeatTurnState[seatControls.Length];
        for (int i = 0; i < seatControls.Length; i++)
        {
            _seats[i] = new SeatTurnState(i, seatControls[i]);
        }
    }

    public SeatTurnState GetSeat(int seat) => _seats[ValidateSeat(seat)];

    public bool[] GetWaitingRelSeats(int actingSeat)
    {
        int n = _seats.Length;
        bool[] rel = new bool[n];
        for (int r = 0; r < n; r++)
        {
            int abs = (actingSeat + r) % n;
            rel[r] = _seats[abs].Waiting;
        }
        return rel;
    }

    public void OnCombatStarted(bool[]? aliveMask = null)
    {
        _inCombat = true;
        _turnNumber = 1;
        _partnerGoThisTurn = false;
        BoardEpoch++;
        for (int i = 0; i < _seats.Length; i++)
        {
            _seats[i].Alive = aliveMask == null || (i < aliveMask.Length && aliveMask[i]);
            _seats[i].EndedTurn = false;
            _seats[i].Waiting = false;
            _seats[i].ForcedNoWait = false;
            _seats[i].WaitSinceEpoch = 0;
        }
    }

    public void OnCombatEnded()
    {
        _inCombat = false;
        _partnerGoThisTurn = false;
        BoardEpoch++;
        for (int i = 0; i < _seats.Length; i++)
        {
            _seats[i].EndedTurn = false;
            _seats[i].Waiting = false;
            _seats[i].ForcedNoWait = false;
        }
    }

    public void OnTurnStarted(int turnNumber, bool[]? aliveMask = null)
    {
        _inCombat = true;
        _turnNumber = turnNumber;
        _partnerGoThisTurn = false;
        BoardEpoch++;
        for (int i = 0; i < _seats.Length; i++)
        {
            if (aliveMask != null && i < aliveMask.Length)
            {
                _seats[i].Alive = aliveMask[i];
            }
            _seats[i].EndedTurn = false;
            _seats[i].Waiting = false;
            _seats[i].ForcedNoWait = false;
            _seats[i].WaitSinceEpoch = 0;
        }
    }

    public void SetSeatAlive(int seat, bool alive)
    {
        int s = ValidateSeat(seat);
        if (_seats[s].Alive == alive)
        {
            return;
        }
        _seats[s].Alive = alive;
        if (!alive)
        {
            _seats[s].Waiting = false;
            _seats[s].ForcedNoWait = false;
        }
        BoardEpoch++;
        ResolveConcurrentDeadlock();
    }

    public bool ShouldQuerySeat(int seat)
    {
        int s = ValidateSeat(seat);
        if (!_inCombat)
        {
            return false;
        }
        SeatTurnState st = _seats[s];
        return st.Control == SeatControlMode.AiPartner && st.Alive && !st.EndedTurn && !st.Waiting;
    }

    public bool CanOfferWait(int seat)
    {
        int s = ValidateSeat(seat);
        if (!_inCombat)
        {
            return false;
        }
        SeatTurnState self = _seats[s];
        if (!self.Alive || self.EndedTurn || self.ForcedNoWait)
        {
            return false;
        }
        for (int other = 0; other < _seats.Length; other++)
        {
            if (other == s)
            {
                continue;
            }
            SeatTurnState o = _seats[other];
            if (!o.Alive || o.EndedTurn)
            {
                continue;
            }
            if (o.Control == SeatControlMode.Human)
            {
                if (!_partnerGoThisTurn)
                {
                    return true;
                }
                continue;
            }
            if (!o.Waiting)
            {
                return true;
            }
        }
        return false;
    }

    public int OnModelChoseWait(int seat, ulong replyEpoch)
    {
        int s = ValidateSeat(seat);
        if (!_inCombat || replyEpoch != BoardEpoch)
        {
            return -1;
        }
        SeatTurnState st = _seats[s];
        if (!st.Alive || st.EndedTurn)
        {
            return -1;
        }
        if (!CanOfferWait(s))
        {
            st.Waiting = false;
            st.ForcedNoWait = true;
            return s;
        }
        st.Waiting = true;
        st.WaitSinceEpoch = BoardEpoch;
        return ResolveConcurrentDeadlock();
    }

    public void OnTeammateActed(int actorSeat)
    {
        int actor = ValidateSeat(actorSeat);
        BoardEpoch++;
        for (int i = 0; i < _seats.Length; i++)
        {
            _seats[i].ForcedNoWait = false;
            if (i != actor && _seats[i].Waiting)
            {
                _seats[i].Waiting = false;
            }
        }
    }

    public int OnSeatEndedTurn(int actorSeat)
    {
        int actor = ValidateSeat(actorSeat);
        _seats[actor].EndedTurn = true;
        _seats[actor].Waiting = false;
        _seats[actor].ForcedNoWait = false;
        BoardEpoch++;
        for (int i = 0; i < _seats.Length; i++)
        {
            if (i != actor)
            {
                _seats[i].Waiting = false;
                _seats[i].ForcedNoWait = false;
            }
        }
        return ResolveConcurrentDeadlock();
    }

    public void OnSeatUndidEndTurn(int actorSeat)
    {
        int actor = ValidateSeat(actorSeat);
        _seats[actor].EndedTurn = false;
        _seats[actor].Waiting = false;
        _seats[actor].ForcedNoWait = false;
        BoardEpoch++;
        for (int i = 0; i < _seats.Length; i++)
        {
            _seats[i].ForcedNoWait = false;
            if (i != actor)
            {
                _seats[i].Waiting = false;
            }
        }
    }

    public int TriggerPartnerGo()
    {
        if (!_inCombat)
        {
            return -1;
        }
        _partnerGoThisTurn = true;
        BoardEpoch++;
        for (int i = 0; i < _seats.Length; i++)
        {
            if (_seats[i].Control == SeatControlMode.AiPartner && _seats[i].Alive && !_seats[i].EndedTurn)
            {
                _seats[i].Waiting = false;
                _seats[i].ForcedNoWait = false;
            }
        }
        return ResolveConcurrentDeadlock();
    }

    public int ResolveConcurrentDeadlock()
    {
        if (!_inCombat)
        {
            return -1;
        }
        int lowestWaitingAi = -1;
        bool anyActiveNonWaiting = false;
        for (int i = 0; i < _seats.Length; i++)
        {
            SeatTurnState st = _seats[i];
            if (!st.Alive || st.EndedTurn)
            {
                continue;
            }
            if (st.Control == SeatControlMode.Human)
            {
                if (!_partnerGoThisTurn)
                {
                    anyActiveNonWaiting = true;
                }
                continue;
            }
            if (!st.Waiting)
            {
                anyActiveNonWaiting = true;
            }
            else if (lowestWaitingAi < 0)
            {
                lowestWaitingAi = i;
            }
        }
        if (!anyActiveNonWaiting && lowestWaitingAi >= 0)
        {
            _seats[lowestWaitingAi].Waiting = false;
            _seats[lowestWaitingAi].ForcedNoWait = true;
            return lowestWaitingAi;
        }
        return -1;
    }

    public int CurrentTurn => _turnNumber;

    private int ValidateSeat(int seat)
    {
        if (seat < 0 || seat >= _seats.Length)
        {
            throw new ArgumentOutOfRangeException(nameof(seat), $"Seat {seat} out of range [0, {_seats.Length}).");
        }
        return seat;
    }
}
