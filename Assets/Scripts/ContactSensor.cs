using System.Collections.Generic;
using UnityEngine;

public class ContactSensor : MonoBehaviour
{
    private readonly HashSet<Collider> groundContacts
        = new HashSet<Collider>();

    public bool IsGrounded => groundContacts.Count > 0;

    private void OnCollisionEnter(Collision collision)
    {
        RegisterContact(collision);
    }

    private void OnCollisionStay(Collision collision)
    {
        RegisterContact(collision);
    }

    private void OnCollisionExit(Collision collision)
    {
        groundContacts.Remove(collision.collider);
    }

    private void RegisterContact(Collision collision)
    {
        if (collision.collider.CompareTag("Ground"))
        {
            groundContacts.Add(collision.collider);
        }
    }

    public void ResetSensor()
    {
        groundContacts.Clear();
    }
}
